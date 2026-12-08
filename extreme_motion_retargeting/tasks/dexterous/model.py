"""Robot hand model and CARD's Eq. 1 objective in JAX (frax kinematics).

The robot is a ``frax.Robot`` of the robot's URDF with a quaternion floating base (frax's
``q = [p, wxyz, theta]``, ``v = [world linear velocity, body angular velocity, theta_dot]``). The
floating base is the URDF root, CARD's wrist frame, so a CARD configuration ``[t, omega, theta]``
maps to ``[t, quat(omega), theta]`` (same rotation). Links merged by frax (fixed joints) are rebuilt
from their parent frame and the fixed URDF origin. All geometry (pads, apexes, capsules, palm hull,
hand surface) comes from :class:`extreme_motion_retargeting.robots.RobotHand` (float64).

:func:`card_cost` is CARD's objective (``costs.evaluate_costs``, term by term, mm inside the costs,
Tab. 5 weights squared); :func:`select_all` / :func:`merged_rows` are the selection pass and the
least-squares / hard-test rows that :mod:`extreme_motion_retargeting.tasks.dexterous.solver`
linearizes, with the discrete Eq. 2 selection, the near hand samples and the binding hull planes
held fixed inside one linearization.
"""

from __future__ import annotations

from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64

# CPU only, float64, one thread (set before JAX is first imported; a process that imported JAX
# earlier keeps its own settings, and x64 is forced below in any case).
configure_jax_env()

import math  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

enable_x64()
warnings.filterwarnings("ignore", message=r"\[frax\]")

MM = 1000.0
SQRT_HALF = math.sqrt(0.5)


# --------------------------------------------------------------------------- rotations
def aa_to_quat(w):
    """wxyz quaternion of an axis-angle vector ``w`` (series expansion near zero)."""
    th2 = jnp.dot(w, w)
    small = th2 < 1e-12
    th = jnp.sqrt(jnp.where(small, 1.0, th2))
    half_sinc = jnp.where(small, 0.5 - th2 / 48.0, jnp.sin(0.5 * th) / th)
    cos_half = jnp.where(small, 1.0 - th2 / 8.0, jnp.cos(0.5 * th))
    return jnp.concatenate([cos_half[None], half_sinc * w])


def quat_to_aa(q):
    """Principal axis-angle (|omega| <= pi) of a wxyz quaternion."""
    q = q / jnp.linalg.norm(q)
    q = jnp.where(q[0] < 0.0, -q, q)
    v = q[1:]
    s2 = jnp.dot(v, v)
    small = s2 < 1e-16
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    scale = jnp.where(small, 2.0 / q[0], 2.0 * jnp.arctan2(s, q[0]) / s)
    return scale * v


def aa_nearest(w, w_ref):
    """``extreme_motion_retargeting.geometry.rotations.axis_angle_nearest``: the representative of w nearest w_ref."""
    th2 = jnp.dot(w, w)
    small = th2 < 1e-6
    th = jnp.sqrt(jnp.where(small, 1.0, th2))
    u = w / th
    k = jax.lax.stop_gradient(jnp.round((jnp.dot(u, w_ref) - th) / (2.0 * math.pi)))
    return jnp.where(small, w, u * (th + 2.0 * math.pi * k))


def card_to_x(q):
    """CARD ``[t, omega, theta]`` (28) -> frax ``[t, wxyz, theta]`` (29)."""
    return jnp.concatenate([q[:3], aa_to_quat(q[3:6]), q[6:]])


def x_to_card(x):
    """frax configuration -> CARD configuration with the principal omega (|omega| <= pi)."""
    return jnp.concatenate([x[:3], quat_to_aa(x[3:7]), x[7:]])


# --------------------------------------------------------------------------- geometry
def segment_segment_distance(p0, p1, q0, q1, eps=1e-12):
    """``extreme_motion_retargeting.geometry.segments.segment_segment_distance`` (Ericson 5.1.9), batched."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = jnp.sum(d1 * d1, -1)
    e = jnp.sum(d2 * d2, -1)
    b = jnp.sum(d1 * d2, -1)
    c = jnp.sum(d1 * r, -1)
    f = jnp.sum(d2 * r, -1)
    a_s, e_s = jnp.maximum(a, eps), jnp.maximum(e, eps)
    q_point = e <= eps
    denom = a * e - b * b
    parallel = denom <= eps * a_s * e_s
    s = jnp.where(parallel, 0.0, (b * f - c * e) / jnp.where(parallel, 1.0, denom))
    s = jnp.clip(s, 0.0, 1.0)
    t = (b * s + f) / e_s
    s = jnp.where(t < 0, jnp.clip(-c / a_s, 0.0, 1.0), jnp.where(t > 1, jnp.clip((b - c) / a_s, 0.0, 1.0), s))
    t = jnp.clip(t, 0.0, 1.0)
    s = jnp.where(q_point, jnp.clip(-c / a_s, 0.0, 1.0), s)
    t = jnp.where(q_point, 0.0, t)
    diff = p0 + s[..., None] * d1 - q0 - t[..., None] * d2
    return jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-30)


def pad_shape_operators(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, k: int = 10) -> np.ndarray:
    """Per pad sample, the tangent-plane map K with n(s0 + ds) ~ n(s0) + K ds (shape operator).

    Least-squares fit over the k nearest valid samples of the same pad, projected onto the
    tangent plane on both sides. ``[F, S, 3, 3]`` (zeros for invalid samples).
    """
    import hashlib

    points, normals, valid = (np.ascontiguousarray(a) for a in (points, normals, valid))
    key = hashlib.sha1(b"".join([a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()
                                 for a in (points, normals, valid)]) + str(k).encode()).hexdigest()
    if key not in _PAD_SHAPE_MEMO:  # both solvers of a process build the same robot's model (about 2 s each)
        _PAD_SHAPE_MEMO[key] = _pad_shape_operators(points, normals, valid, k)
    return _PAD_SHAPE_MEMO[key].copy()


_PAD_SHAPE_MEMO: dict[str, np.ndarray] = {}


def _pad_shape_operators(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    F, S, _ = points.shape
    out = np.zeros((F, S, 3, 3))
    for f in range(F):
        idx = np.flatnonzero(valid[f])
        p, n = points[f, idx], normals[f, idx]
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        nb = np.argsort(d, axis=1)[:, :k]
        dS = p[nb] - p[:, None]  # [M, k, 3]
        dN = n[nb] - n[:, None]
        A = np.einsum("mki,mkj->mij", dS, dS) + 1e-10 * np.eye(3)
        B = np.einsum("mki,mkj->mij", dN, dS)
        K = B @ np.linalg.inv(A)
        Pt = np.eye(3) - n[:, :, None] * n[:, None, :]
        out[f, idx] = Pt @ K @ Pt
    return out


def cached_pad_shape_operators(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, k: int = 10) -> np.ndarray:
    """:func:`pad_shape_operators` through the disk cache of derived tables
    (:mod:`extreme_motion_retargeting.array_cache`): the fit takes over a second for a hand's pads and
    depends on the hand's geometry only. The stored table is the computed one, bit for bit."""
    from extreme_motion_retargeting.array_cache import array_key, cached_arrays

    points, normals, valid = np.asarray(points), np.asarray(normals), np.asarray(valid)
    key = array_key(pad_shape_operators, points, normals, valid, int(k), np.__version__)
    return cached_arrays("pad_shape", key, lambda: {"K": pad_shape_operators(points, normals, valid, k)})["K"]


def farthest_normals(normals: np.ndarray, k: int) -> np.ndarray:
    """Indices of k planes whose normals are spread by farthest-point sampling."""
    k = min(k, len(normals))
    idx = [0]
    d = np.full(len(normals), np.inf)
    for _ in range(k - 1):
        d = np.minimum(d, np.linalg.norm(normals - normals[idx[-1]], axis=-1))
        idx.append(int(d.argmax()))
    return np.asarray(idx)


# --------------------------------------------------------------------------- coupled joints
class CoupledFrax:
    """A frax robot seen in the hand's actuated coordinates (mimic or polynomial followers).

    frax models every moving URDF joint as its own coordinate, followers included. Here the
    configuration is ``x = [t, wxyz, theta]`` with ``theta`` the actuated joints only, and frax joint
    ``i`` takes ``p_i(theta[source_i]) = sum_k coef[i, k] theta[source_i]**k`` (``RobotHand.joint_coupling``),
    so the velocity is ``v = [base linear, base angular, theta_dot]`` and a frax Jacobian maps to it
    through ``E(x) = d v_frax / d v`` (``p_i'`` in the follower rows). It offers what the dexterous
    solvers use of a ``frax.Robot``: ``nq``, ``nv``, ``joint_names``, ``joint_to_world_transforms``
    (frax's frames, one per moving joint), ``integrate``, and the Jacobians through
    :func:`joint_jacobians` (they depend on ``x``, not only on the frames).
    """

    def __init__(self, robot: Any, source: np.ndarray, coef: np.ndarray, joint_names: list[str]) -> None:
        self.base = robot
        n = len(joint_names)
        self.joint_names = list(robot.joint_names[:6]) + list(joint_names)
        self.nq, self.nv = 7 + n, 6 + n
        self._src = np.asarray(source, np.int64)
        coef = np.asarray(coef, np.float64)
        self._coef = jnp.asarray(coef)
        self._dcoef = jnp.asarray(coef[:, 1:] * np.arange(1, coef.shape[1]))
        self._rows = 6 + np.arange(len(self._src))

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
        return self.base.joint_to_world_transforms(self.expand(x))

    def joint_jacobians(self, x, tfs):
        """frax's joint-frame Jacobians ``[nv_frax, 3, nv]`` in ``v`` at ``x`` (``tfs`` its frames)."""
        Jv, Jw = self.base._joint_jacobians(tfs)
        E = jnp.zeros((self.base.nv, self.nv)).at[:6, :6].set(jnp.eye(6))
        E = E.at[self._rows, 6 + self._src].set(self._horner(self._dcoef, x[7:][self._src]))
        return Jv @ E, Jw @ E

    def integrate(self, x, v, dt):
        """frax's quaternion-base ``integrate``: it moves the base by ``v[:6]`` and adds ``v[6:] dt``
        to ``x[7:]``, whatever their length, so it applies to the actuated coordinates as is."""
        return self.base.integrate(x, v, dt)


def joint_jacobians(robot: Any, x, tfs):
    """Joint-frame Jacobians ``(Jv, Jw)`` of a ``frax.Robot`` (``_joint_jacobians(tfs)``) or of a
    :class:`CoupledFrax` at ``x``; ``tfs = robot.joint_to_world_transforms(x)``."""
    if isinstance(robot, CoupledFrax):
        return robot.joint_jacobians(x, tfs)
    return robot._joint_jacobians(tfs)


# --------------------------------------------------------------------------- model
class HandModel:
    """frax robot + CARD geometry. ``poses(x)`` gives CARD's 33 link poses ``[L, 4, 4]``.

    ``x`` holds the actuated joints only: with mimic or coupled followers (``R["mech_joint_names"]``)
    ``robot`` is a :class:`CoupledFrax` over a frax model of every moving joint."""

    def __init__(self, R: dict, urdf_path: str, *, palm_coarse_planes: int = 64, palm_candidates: int = 8):
        import frax

        self.R = R
        self.link_names = [str(s) for s in R["link_names"]]
        self.joint_names = [str(s) for s in R["joint_names"]]
        # The URDF path is only used to build the frax model in this process (never stored).
        if "mech_joint_names" in R:
            mech = [str(s) for s in R["mech_joint_names"]]
            frames = frax.Robot(str(urdf_path), joint_ordering=mech, floating_base="quaternion")
            assert list(frames.joint_names[6:]) == mech
            self.robot = CoupledFrax(frames, R["mech_source"], R["mech_coef"], self.joint_names)
        else:
            self.robot = frames = frax.Robot(str(urdf_path), joint_ordering=self.joint_names,
                                             floating_base="quaternion")
        self._urdf_file = Path(urdf_path)  # read for the key of :meth:`rest_poses`
        rb = self.robot
        assert list(rb.joint_names[6:]) == self.joint_names
        self.nq, self.nv, self.n_joints = rb.nq, rb.nv, len(self.joint_names)
        # CARD link -> how to get its world pose from frax's joint frames.
        L = len(self.link_names)
        self.link_src: list[tuple[str, int, Any]] = [("base", 5, None)] + [None] * (L - 1)
        jidx = {n: i for i, n in enumerate(frames.joint_names)}
        for k in range(len(R["kin_name"])):  # parent-before-child order
            child, parent, typ = int(R["kin_child"][k]), int(R["kin_parent"][k]), str(R["kin_type"][k])
            if typ == "fixed":
                self.link_src[child] = ("fixed", parent, np.asarray(R["kin_origin"][k]))
            else:
                self.link_src[child] = ("joint", jidx[str(R["kin_name"][k])], None)
        def f(k: str) -> Any:
            return jnp.asarray(R[k])

        self.q_lower, self.q_upper = np.asarray(R["q_lower"]), np.asarray(R["q_upper"])
        self.pad_link = np.asarray(R["pad_link_index"])
        self.pad_pts = f("pad_points_local")
        self.pad_nrm = f("pad_normals_local")
        self.pad_valid = jnp.asarray(R["pad_valid"])
        self.pad_pts_sq = jnp.sum(self.pad_pts**2, -1)
        self.solver_mask = self.pad_valid
        self.pad_shape = jnp.asarray(cached_pad_shape_operators(R["pad_points_local"], R["pad_normals_local"],
                                                                R["pad_valid"]))
        self.long_axis = f("long_axis_local")
        # palmar direction of every pad link (link frame); zeros when absent (orientation rows off)
        self.palmar_dir = f("palmar_dir_local") if "palmar_dir_local" in R else jnp.zeros((len(self.pad_link), 3))
        self.tip_link = np.asarray(R["tip_link_index"])
        self.apex_local, self.belly_local = f("apex_local"), f("belly_local")
        self.cap_link = np.asarray(R["capsule_link_index"])
        self.cap_p0, self.cap_p1, self.cap_r = f("capsule_p0"), f("capsule_p1"), f("capsule_radius")
        self.self_pairs = np.asarray(R["self_pairs"])
        self.self_pair_id = jnp.asarray(R["self_pair_id"])
        self.n_finger_pairs = int(R["num_finger_pairs"])
        self.surf = f("hand_surface_local")
        self.surf_link = np.asarray(R["hand_surface_link_index"])
        self.palm_link = int(R["palm_link_index"])
        self.palm_eq = f("palm_hull_equations")
        coarse = farthest_normals(np.asarray(R["palm_hull_equations"])[:, :3], palm_coarse_planes)
        self.palm_eq_coarse = jnp.asarray(np.asarray(R["palm_hull_equations"])[coarse])
        self.palm_test_link = np.asarray(R["palm_test_link_index"])
        self.palm_test_pts = f("palm_test_points_local")  # [Cp, St, 3]
        self.palm_axis = f("palm_test_axis_local")  # [Cp, J, 3]
        self.palm_cover = f("palm_test_cover_radius")  # [Cp]
        self.palm_cand = int(palm_candidates)
        self.n_pad = len(self.pad_link)

    @classmethod
    def from_robot(cls, robot) -> "HandModel":
        """Geometry of a :class:`extreme_motion_retargeting.robots.RobotHand` in float64 (rebuilt from its config when the
        given model is float32, so the JAX objective matches CARD's float64 costs)."""
        import torch

        from extreme_motion_retargeting.robots import RobotHand

        r = robot if robot.dtype == torch.float64 else RobotHand.from_config(robot.config.name, dtype=torch.float64)
        kin = r.kinematics
        li = r.link_index
        t = lambda x: x.detach().cpu().numpy()  # noqa: E731
        R = {
            "link_names": np.asarray(r.link_names), "joint_names": np.asarray(r.joint_names),
            "kin_parent": np.asarray([li[j.parent] for j in kin.joints]),
            "kin_child": np.asarray([li[j.child] for j in kin.joints]),
            "kin_type": np.asarray([j.type for j in kin.joints]), "kin_name": np.asarray([j.name for j in kin.joints]),
            "kin_origin": np.stack([j.origin for j in kin.joints]),
            "palm_link_index": np.asarray(r.palm_link_index), "palm_hull_equations": r.palm_hull.equations,
            "num_finger_pairs": np.asarray(len(r.finger_pairs)),
        }
        moving = [j for j in kin.joints if j.type != "fixed"]  # parent-before-child order
        if any(j.mimic is not None or j.coupling is not None for j in moving):
            coupling = [r.joint_coupling[j.name] for j in moving]
            R["mech_joint_names"] = np.asarray([j.name for j in moving])
            R["mech_source"] = np.asarray([c[0] for c in coupling])
            coef = np.zeros((len(coupling), max(len(c[1]) for c in coupling)))
            for i, (_, c) in enumerate(coupling):
                coef[i, : len(c)] = c
            R["mech_coef"] = coef
        for name in ("q_lower", "q_upper", "pad_link_index", "pad_points_local", "pad_normals_local", "pad_valid",
                     "long_axis_local", "palmar_dir_local", "tip_link_index", "apex_local", "belly_local", "capsule_link_index",
                     "capsule_p0", "capsule_p1", "capsule_radius", "self_pairs", "self_pair_id",
                     "palm_test_link_index", "palm_test_points_local", "palm_test_axis_local",
                     "palm_test_cover_radius", "hand_surface_local", "hand_surface_link_index"):
            R[name] = t(getattr(r, name))
        return cls(R, r.config.urdf_path)

    def with_surface(self, surf: np.ndarray, surf_link: np.ndarray) -> "HandModel":
        """Shallow copy with replaced hand-object collision samples ``(surf [Ns, 3], surf_link [Ns])``,
        sorted by link index so per-link sample blocks stay contiguous."""
        import copy

        sl = np.asarray(surf_link, np.int64).reshape(-1)
        pts = np.asarray(surf, np.float64).reshape(len(sl), 3)
        order = np.argsort(sl, kind="stable")
        out = copy.copy(self)
        out.surf = jnp.asarray(pts[order])
        out.surf_link = sl[order]
        return out

    # ------------------------------------------------------------------ kinematics
    def poses(self, x):
        tfs = self.robot.joint_to_world_transforms(x)
        out = []
        for kind, i, origin in self.link_src:
            if kind == "fixed":
                out.append(out[i] @ jnp.asarray(origin))
            else:
                out.append(tfs[i])
        return jnp.stack(out)

    def rest_poses(self) -> np.ndarray:
        """``[L, 4, 4]`` :meth:`poses` at rest with the root at the identity. Outside a compiled program
        frax's kinematics run one small JAX operation at a time (about half a second), so the table is
        kept in the disk cache of derived tables (:mod:`extreme_motion_retargeting.array_cache`), keyed by
        the URDF's content, the joint and link layout and the frax / JAX code that computes it."""
        import inspect

        from extreme_motion_retargeting.array_cache import array_key, cached_arrays

        x0 = np.r_[np.zeros(3), 1.0, np.zeros(3), np.zeros(self.n_joints)]
        frames = getattr(self.robot, "base", self.robot)  # the frax model under a CoupledFrax
        frax_code = Path(inspect.getsourcefile(type(frames).joint_to_world_transforms))
        coupled = () if frames is self.robot else (inspect.getsource(CoupledFrax), *(
            np.asarray(self.R[k]) for k in ("mech_joint_names", "mech_source", "mech_coef")))
        key = array_key(self._urdf_file, self.joint_names, self.link_names, [list(src) for src in self.link_src], x0,
                        frax_code, HandModel.poses, jax.__version__, np.__version__, *coupled)
        return cached_arrays("hand_rest_poses", key, lambda: {"P": np.asarray(self.poses(jnp.asarray(x0)))})["P"]

    def poses_card(self, q):
        return self.poses(card_to_x(q))

    # ------------------------------------------------------------------ pieces
    def select(self, P, ref, solver: bool = False):
        """Eq. 2 selection on all pads at link poses P (no gradient): sample index [F].

        ``solver=True`` (only from the solver's rows / merit, never from :func:`card_cost`) uses
        ``self.solver_mask`` (CARD's valid samples, the same set)."""
        P = jax.lax.stop_gradient(P)
        T = P[self.pad_link]
        Rm, p = T[:, :3, :3], T[:, :3, 3]
        c_loc = jnp.einsum("fji,fj->fi", Rm, ref["c"] - p)
        a = ref["alpha"][:, None]
        aim = (c_loc + a * ref["psi"]) / (1.0 + a)
        score = self.pad_pts_sq - 2.0 * jnp.einsum("fk,fsk->fs", aim, self.pad_pts)
        score = jnp.where(self.solver_mask if solver else self.pad_valid, score, jnp.inf)
        return jnp.argmin(score, axis=-1)

    def selected_local(self, idx):
        ar = jnp.arange(self.n_pad)
        return self.pad_pts[ar, idx], self.pad_nrm[ar, idx]

    def surface_world(self, P):
        T = P[self.surf_link]
        return jnp.einsum("nij,nj->ni", T[:, :3, :3], self.surf) + T[:, :3, 3]

    def object_depth_mm(self, P, ref):
        """Depth (mm, >= 0) of every hand surface sample in the frame's hull (0 without hull)."""
        return self.depth_from_points(self.surface_world(P), ref)

    def depth_from_points(self, X, ref, max_inside: int = 2048):
        """Hull depth (mm) of points X [N, 3]. As CARD's ``penetration``, only points inside the
        hull's bounding sphere are tested against the planes: up to ``max_inside`` of them in a
        gathered batch, all points when there are more (the result is the same)."""
        d2 = jnp.sum((X - ref["obj_center"]) ** 2, -1)
        inside = d2 <= ref["obj_radius"] ** 2
        n_in = jnp.sum(inside)

        def dense(_):
            return jnp.maximum(-object_value(X @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0)

        def sparse(_):
            idx = jnp.nonzero(inside, size=max_inside, fill_value=0)[0]
            dep = jnp.maximum(-object_value(X[idx] @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0)
            dep = jnp.where(jnp.arange(max_inside) < n_in, dep, 0.0)
            return jnp.zeros(X.shape[0], X.dtype).at[idx].max(dep)

        depth = jax.lax.cond(n_in > max_inside, dense, sparse, None)
        return depth * MM * ref["has_obj"]

    def depth_at(self, P, ref, pts, planes):
        """Differentiable depth (mm, >= 0) of chosen samples against their chosen plane."""
        Tp = P[jnp.asarray(self.surf_link)[pts]]
        X = jnp.einsum("nij,nj->ni", Tp[:, :3, :3], self.surf[pts]) + Tp[:, :3, 3]
        val = jnp.sum(X * ref["obj_n"][planes], -1) + ref["obj_b"][planes]
        return jnp.maximum(-val, 0.0) * MM * ref["has_obj"]

    def self_gaps_mm(self, P):
        T = P[self.cap_link]
        p0 = jnp.einsum("cij,cj->ci", T[:, :3, :3], self.cap_p0) + T[:, :3, 3]
        p1 = jnp.einsum("cij,cj->ci", T[:, :3, :3], self.cap_p1) + T[:, :3, 3]
        ci, cj = self.self_pairs[:, 0], self.self_pairs[:, 1]
        g = segment_segment_distance(p0[ci], p1[ci], p0[cj], p1[cj]) - self.cap_r[ci] - self.cap_r[cj]
        return jax.ops.segment_min(g, self.self_pair_id, num_segments=self.n_finger_pairs) * MM

    def other_hand_gaps(self, P, ref):
        """Per own collision capsule: its gap (mm) to the nearest capsule of the other hand of a two-hand clip
        (``ref["oh_p0"] / ref["oh_p1"] [C', 3]``, radii ``ref["oh_r"] [C']``, fixed), the points realising it
        on both segments and the unit direction from the other capsule to this one."""
        T = P[self.cap_link]
        p0 = jnp.einsum("cij,cj->ci", T[:, :3, :3], self.cap_p0) + T[:, :3, 3]
        p1 = jnp.einsum("cij,cj->ci", T[:, :3, :3], self.cap_p1) + T[:, :3, 3]
        C, D = p0.shape[0], ref["oh_p0"].shape[0]
        a0, a1 = jnp.repeat(p0, D, 0), jnp.repeat(p1, D, 0)
        b0, b1 = jnp.tile(ref["oh_p0"], (C, 1)), jnp.tile(ref["oh_p1"], (C, 1))
        g = (segment_segment_distance(a0, a1, b0, b1) - jnp.repeat(self.cap_r, D) - jnp.tile(ref["oh_r"], C)).reshape(C, D)
        k = jnp.argmin(g, -1)
        return g[jnp.arange(C), k] * MM, k, p0, p1

    def _palm_frame(self, P, local, link_rows):
        """Points ``local[Cp, K, 3]`` on the tested links -> palm frame ``[Cp, K, 3]``."""
        Tpalm = P[self.palm_link]
        Rp, pp = Tpalm[:3, :3], Tpalm[:3, 3]
        T = P[self.palm_test_link[link_rows]] if link_rows is not None else P[self.palm_test_link]
        X = jnp.einsum("cij,ckj->cki", T[:, :3, :3], local) + T[:, None, :3, 3]
        return jnp.einsum("ji,ckj->cki", Rp, X - pp)

    def palm_select(self, P, skip_mm: float = 8.0):
        """Per tested link: the point bounding its palm-hull gap from below (no gradient).

        Returns ``(local [Cp, 3], offset [Cp], plane [Cp])``: the link-frame point, a radius
        subtracted from its plane bound, and the binding hull plane, so that
        ``n_plane . x + b - offset`` (palm frame) is the solver's gap of the link.
        Coarse stage (as CARD's palm_finger_gaps): plane bound of the capsule axis points minus
        the cover radius. If every link's coarse bound is above ``skip_mm`` the coarse point is
        used; otherwise every link is refined over its hand-surface samples: candidates are the
        ``palm_candidates`` samples with the smallest bound under a farthest-normal subset of
        the hull planes, and the exact plane bound (all planes) picks the minimum.
        """
        P = jax.lax.stop_gradient(P)
        eq = self.palm_eq
        Xa = self._palm_frame(P, self.palm_axis, None)  # [Cp, J, 3]
        va = jnp.einsum("cjk,hk->cjh", Xa, eq[:, :3]) + eq[:, 3]
        lba = jnp.max(va, -1)
        ja = jnp.argmin(lba, -1)
        ar = jnp.arange(Xa.shape[0])
        coarse = lba[ar, ja] - self.palm_cover
        coarse_out = (self.palm_axis[ar, ja], self.palm_cover, jnp.argmax(va[ar, ja], -1))

        def refine(_):
            X = self._palm_frame(P, self.palm_test_pts, None)
            cq = jnp.max(jnp.einsum("csk,hk->csh", X, self.palm_eq_coarse[:, :3]) + self.palm_eq_coarse[:, 3], -1)
            cand = []
            for _ in range(self.palm_cand):  # a few smallest coarse bounds per link (argmin + mask)
                j = jnp.argmin(cq, -1)
                cand.append(j)
                cq = cq.at[ar, j].set(jnp.inf)
            cand = jnp.stack(cand, -1)  # [Cp, K]
            Xc = jnp.take_along_axis(X, cand[..., None], axis=1)
            val = jnp.einsum("ckj,hj->ckh", Xc, eq[:, :3]) + eq[:, 3]
            lb = jnp.max(val, -1)
            j = jnp.argmin(lb, -1)
            pt = jnp.take_along_axis(cand, j[:, None], 1)[:, 0]
            plane = jnp.argmax(val[ar, j], -1)
            return self.palm_test_pts[ar, pt], jnp.zeros_like(self.palm_cover), plane

        need = jnp.min(coarse) * MM < skip_mm
        return jax.lax.cond(need, refine, lambda _: coarse_out, None)

    def palm_gap_mm(self, P, sel):
        local, offset, plane = sel
        x = self._palm_frame(P, local[:, None], None)[:, 0]
        e = self.palm_eq[plane]
        return (jnp.sum(x * e[:, :3], -1) + e[:, 3] - offset) * MM

    # ------------------------------------------------------------------ style
    def style_world(self, P, ref):
        Tt = P[self.tip_link]
        apex = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], self.apex_local) + Tt[:, :3, 3]
        belly = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], self.belly_local)
        sp = ref["style_pads"]
        Rl = P[jnp.asarray(self.pad_link)[sp]][:, :3, :3]
        axes = jnp.einsum("rij,rj->ri", Rl, self.long_axis[sp])
        return apex, belly, axes


# --------------------------------------------------------------------------- objective
def smooth_parts(q, ref):
    """Step from q^- (translation, chart rotation, joints), minus the reference step ``ref["dq_ref"]``
    when the frame carries one (``FraxSettings.smooth_follow``)."""
    dw = aa_nearest(q[3:6], ref["q_prev"][3:6]) - ref["q_prev"][3:6]
    dt, dth = q[:3] - ref["q_prev"][:3], q[6:] - ref["q_prev"][6:]
    if "dq_ref" in ref:
        r = ref["dq_ref"]
        dt, dw, dth = dt - r[:3], dw - r[3:6], dth - r[6:]
    return dt, dw, dth


def card_cost(model: HandModel, q, ref, cfg) -> dict:
    """Exact CARD objective (``evaluate_costs``) of a CARD configuration q under frame ref."""
    P = model.poses_card(q)
    idx = model.select(P, ref)
    s_loc, n_loc = model.selected_local(idx)
    T = P[model.pad_link]
    s_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3]
    n_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], n_loc)
    act = ref["active"]
    rho2 = ref["rho"] ** 2 * act
    reach_a = jnp.sum(((s_w - ref["c"]) * MM) ** 2, -1)
    cos = jnp.sum(n_w * ref["d"], -1)
    reach = jnp.sum(rho2 * cfg["w_c"] ** 2 * reach_a)
    cone = jnp.sum(rho2 * cfg["w_c"] ** 2 * cfg["lam"] * cfg["r_mm"] ** 2 * (1.0 - cos))
    slip = jnp.sum(rho2 * cfg["w_fix"] ** 2 * jnp.sum(((s_loc - ref["prev_s"]) * MM) ** 2, -1) * ref["prev_valid"])
    apex, belly, axes = model.style_world(P, ref)
    fw = ref["finger_w"]
    tip = jnp.sum(fw * jnp.sum(((apex - ref["apex_h"]) * MM) ** 2, -1)) * cfg["w_tip"] ** 2
    nrm = jnp.sum(fw * (1.0 - jnp.sum(belly * ref["normal_h"], -1))) * cfg["w_n"] ** 2
    bone = jnp.sum(ref["region_w"] * (1.0 - jnp.sum(axes * ref["axis_h"], -1))) * cfg["w_b"] ** 2
    dt, dw, dth = smooth_parts(q, ref)
    smooth = ref["has_prev"] * (cfg["w_theta"] ** 2 * jnp.sum(dth**2) + cfg["w_t"] ** 2 * jnp.sum((dt * MM) ** 2)
                                + cfg["w_omega"] ** 2 * jnp.sum(dw**2))
    h = model.self_gaps_mm(P)
    coll_self = cfg["w_self"] ** 2 * jnp.sum(jnp.maximum(cfg.get("m_self_mm", cfg["m_mm"]) - h, 0.0) ** 2)
    depth = model.object_depth_mm(P, ref)
    coll_obj = cfg["w_obj"] ** 2 * jnp.sum(jnp.maximum(depth - cfg["eps_mm"], 0.0) ** 2)
    max_pen = jnp.max(depth)
    palm = jnp.min(model.palm_gap_mm(P, model.palm_select(P)))
    contact = reach + cone + slip
    style = tip + nrm + bone
    collision = coll_self + coll_obj
    total = contact + style + smooth + collision
    return dict(reach=reach, cone=cone, anti_slip=slip, contact=contact, style_tip=tip, style_normal=nrm,
                style_bone=bone, style=style, smooth=smooth, collision_self=coll_self, collision_obj=coll_obj,
                collision=collision, total=total, max_penetration_mm=max_pen, palm_gap_lb_mm=palm,
                n_barrier_points=jnp.sum(depth > cfg["eps_mm"]), s_index=idx, s_local=s_loc)


# --------------------------------------------------------------------------- object parts
# The object is a union of convex parts (one part: the pseudo-object's hull). Its planes are laid
# out part by part, ``ref["obj_n"] [P * H, 3]``, with ``ref["obj_parts"] [P]`` flagging the parts
# that exist; padding planes (n = 0, b = -1e3) never bind.
def _part_values(V, ref):
    n_parts = ref["obj_parts"].shape[-1]
    Vp = V.reshape(V.shape[:-1] + (n_parts, V.shape[-1] // n_parts))
    s = jnp.max(Vp, -1)
    return Vp, jnp.where(ref["obj_parts"] > 0, s, jnp.inf)


def object_value(V, ref):
    """Signed plane value of points against the union of parts, from ``V = X n^T + b`` ``[..., P*H]``:
    the smallest over parts of the part's largest plane value (negative inside; its negative is
    the depth)."""
    return jnp.min(_part_values(V, ref)[1], -1)


def binding_plane(V, ref):
    """Index of the plane that sets :func:`object_value` (in the part the point is deepest in)."""
    Vp, s = _part_values(V, ref)
    k = jnp.argmin(s, -1)
    h = Vp.shape[-1]
    j = jnp.argmax(jnp.take_along_axis(Vp, k[..., None, None], axis=-2)[..., 0, :], -1)
    return k * h + j


# --------------------------------------------------------------------------- merged rows
# One stop-gradient selection pass at x, then one linearization of all rows (residuals and
# hard-test barriers) with the selection held fixed. Used by the SQP of solver.py.
def select_all(model: HandModel, P, ref, cfg, k_near: int, near_mm: float):
    """Discrete choices at link poses P (no gradient) and the exact merit pieces.

    Returns the Eq. 2 sample index per pad, the depth of every hand surface sample (mm), the
    first ``k_near`` samples deeper than ``near_mm`` with their binding hull plane (rows of the
    barrier and of the hard penetration test), and the palm-gap sample / plane per tested link.
    """
    P = jax.lax.stop_gradient(P)
    idx = model.select(P, ref, solver=True)
    X = model.surface_world(P)
    depth = model.depth_from_points(X, ref)
    near = depth > near_mm
    n_near = jnp.sum(near)
    # The first k_near near samples (cheap); the k_near deepest when there are more (top_k).
    pts = jax.lax.cond(n_near > k_near, lambda d: jax.lax.top_k(d, k_near)[1].astype(jnp.int64),
                       lambda d: jnp.nonzero(d > near_mm, size=k_near, fill_value=0)[0].astype(jnp.int64), depth)
    valid = jnp.arange(k_near) < n_near
    planes = binding_plane(X[pts] @ ref["obj_n"].T + ref["obj_b"][None], ref)
    return dict(idx=idx, depth=depth, pts=pts, planes=planes, valid=valid.astype(depth.dtype), n_near=n_near,
                palm=model.palm_select(P))


def sliding_contact(model: HandModel, P, ref, sel):
    """First-order model of the Eq. 2 selection around the selected samples (link frames).

    The selected sample follows the blended aim within the tangent plane of the pad at the
    selected sample (point-to-plane, as in ICP), and its normal turns with the pad's shape
    operator: s(q) = s0 + Pt (aim(q) - aim0), n(q) = normalize(n0 + K (s(q) - s0)). Values at
    the linearization point are the exact discrete selection; only the derivatives change.
    """
    s0, n0 = model.selected_local(sel["idx"])
    T = P[model.pad_link]
    Rm, p = T[:, :3, :3], T[:, :3, 3]
    c_loc = jnp.einsum("fji,fj->fi", Rm, ref["c"] - p)
    a = ref["alpha"][:, None]
    aim = (c_loc + a * ref["psi"]) / (1.0 + a)
    daim = aim - jax.lax.stop_gradient(aim)
    ds = daim - n0 * jnp.sum(n0 * daim, -1, keepdims=True)
    s_loc = s0 + ds
    K = model.pad_shape[jnp.arange(model.n_pad), sel["idx"]]
    n = n0 + jnp.einsum("fij,fj->fi", K, ds)
    n_loc = n / jnp.linalg.norm(n, axis=-1, keepdims=True)
    return s_loc, n_loc


def merged_rows(model: HandModel, x, ref, cfg, sel, margin_mm: float, slide: bool = True):
    """(residual rows, hard rows) at x with the choices ``sel`` held fixed.

    Residual rows: every CARD term as in :func:`residuals`; the object barrier only on the
    selected near samples. Hard rows (>= 0 when feasible, QP-tightened by ``margin_mm``):
    delta_max - margin - depth on the near samples (+100 on unused rows), and palm-finger gap
    - m - margin per tested link.
    """
    q = x_to_card(x)
    P = model.poses(x)
    if slide:
        s_loc, n_loc = sliding_contact(model, P, ref, sel)
    else:
        s_loc, n_loc = model.selected_local(sel["idx"])
    T = P[model.pad_link]
    s_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3]
    n_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], n_loc)
    wa = (ref["rho"] * cfg["w_c"] * ref["active"])[:, None]
    r_reach = wa * (s_w - ref["c"]) * MM
    r_cone = wa * math.sqrt(cfg["lam"]) * cfg["r_mm"] * SQRT_HALF * (n_w - ref["d"])
    r_slip = (ref["rho"] * cfg["w_fix"] * ref["active"] * ref["prev_valid"])[:, None] * (s_loc - ref["prev_s"]) * MM
    apex, belly, axes = model.style_world(P, ref)
    sfw = jnp.sqrt(ref["finger_w"])[:, None]
    r_tip = cfg["w_tip"] * sfw * (apex - ref["apex_h"]) * MM
    r_nrm = cfg["w_n"] * SQRT_HALF * sfw * (belly - ref["normal_h"])
    r_bone = cfg["w_b"] * SQRT_HALF * jnp.sqrt(ref["region_w"])[:, None] * (axes - ref["axis_h"])
    dt, dw, dth = smooth_parts(q, ref)
    hp = ref["has_prev"]
    r_smooth = jnp.concatenate([hp * cfg["w_t"] * MM * dt, hp * cfg["w_omega"] * dw, hp * cfg["w_theta"] * dth])
    h = model.self_gaps_mm(P)
    r_self = cfg["w_self"] * jnp.maximum(cfg.get("m_self_mm", cfg["m_mm"]) - h, 0.0)
    if "oh_p0" in ref:  # two-hand solve: gap of every own capsule to the other hand's (DexterousPipeline.run_pair)
        g_hh = model.other_hand_gaps(P, ref)[0]
        r_self = jnp.concatenate([r_self, cfg["w_hh"] * jnp.maximum(cfg["hh_m_mm"] - g_hh, 0.0)])
    # Optional solver-only orientation rows (NOT part of CARD's Eq. 1): on every active pad,
    # the pad link's palmar direction toward the anchor's push direction d, so the pad, not the
    # back or side of the finger, faces the contact (FraxSettings.w_orient; zero rows when 0).
    pdir = jnp.einsum("fij,fj->fi", T[:, :3, :3], model.palmar_dir)
    g = ref["orient_g"] if "orient_g" in ref else jnp.ones_like(ref["rho"])  # human pressed with the pad
    r_orient = (ref["rho"] * ref["active"] * g * cfg.get("w_orient", 0.0))[:, None] * SQRT_HALF * (pdir - ref["d"])
    depth = model.depth_at(P, ref, sel["pts"], sel["planes"])
    r_obj = sel["valid"] * cfg["w_obj"] * jnp.maximum(depth - cfg["eps_mm"], 0.0)
    # Optional solver-only prior (NOT part of CARD's Eq. 1): wrist translation (per mm) and
    # rotation (per rad, chart difference) toward ref["prior_q"]; zero rows when the weights are 0.
    tgt = ref["prior_q"]
    gate = ref.get("prior_gate", hp)  # has_prev, or 1 under FraxSettings.prior_first
    r_prior = gate * jnp.concatenate([ref["prior_wt"] * MM * (q[:3] - tgt[:3]),
                                      ref["prior_wr"] * (aa_nearest(q[3:6], tgt[3:6]) - tgt[3:6]),
                                      ref["prior_wj"] * (q[6:] - tgt[6:])])
    r_main = jnp.concatenate([r_reach.ravel(), r_cone.ravel(), r_slip.ravel(), r_tip.ravel(), r_nrm.ravel(),
                              r_bone.ravel(), r_smooth, r_self, r_orient.ravel(), r_prior])
    h_pen = jnp.where(sel["valid"] > 0, cfg["delta_max_mm"] - margin_mm - depth, 100.0)
    h_palm = model.palm_gap_mm(P, sel["palm"]) - cfg["m_mm"] - margin_mm
    return r_main, r_obj, jnp.concatenate([h_pen, h_palm])
