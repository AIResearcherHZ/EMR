"""Two-stage HOI hand stage: both robot hands planned before the body.

:class:`HandStage` solves each floating hand with the dexterous task's Keypoints + Object mesh method
(:class:`~extreme_motion_retargeting.tasks.dexterous.interaction_mesh.InteractionMeshRetargeter`, the floating
hands of the ``hand_first`` HOI method) and assembles the :class:`HandPlan` the body tracks: the fingers, the
palm in its contacted part's frame, the free-hand palm and the blend between the two, and the hand's collision
spheres. The plan's palm targets are ``hand_first``'s (``HOIPipeline.floating_hands`` / ``palm_world`` and the
per-side palm targets of its stage 3). The solve differs from ``hand_first``'s in these settings:

* ``idle_bypass``: a hand with no contact frame and a palm-target blend of 0 on every frame (only its fingers
  are used) gets the free-hand prior and no solve: the keypoints' palm frame as the palm, the App. C geometric
  initializer's fingers;
* keyframes: the solve runs on a subset of frames, where the hand's keypoints (in the contacted part's frame;
  off contact also in the palm frame) leave the straight line between solved frames by more than
  ``keyframe_tol_mm``, at most ``hold_keyframe_stride`` frames apart on contact and ``free_keyframe_stride``
  off it, and on both sides of every change of contact state or part. The frames in between are interpolated
  (on contact: the palm in the part's frame, off contact: the palm's offset from the keypoints' palm frame;
  the fingers linearly) and solved again where the interpolated hand is deeper in the object than its
  keyframes by more than ``resolve_depth_mm``;
* ``topology_stride``: the Delaunay topology on every that many consecutive solved frames, its edges reused
  in between (:attr:`InteractionMeshSettings.topology_stride`);
* ``wrist_rows``: rows keeping the palm's pitch and yaw relative to the human forearm inside the robot's URDF
  wrist box (on where that box can bind: H2's, not G1's); None or True: on, False: off.

With ``hold_keyframe_stride = free_keyframe_stride = 1`` every frame is solved, as ``hand_first`` does.
:meth:`HandStage.refit` solves the fingers again with the palm held at given poses (the body's achieved ones).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.tasks.hoi.object_stage import (
    contact_blend,
    distance_blend,
    hand_object_distance,
    smooth_off_contact,
    smooth_poses,
)
from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose, palm_from_floating

SIDES = ("right", "left")
FAR, NEAR, HELD = 0, 1, 2

DEFAULTS: dict[str, Any] = {
    "contact_ramp": 10, "near_m": 0.05, "far_m": 0.25, "near_pos_sigma_frames": 3.0, "near_rot_sigma_frames": 6.0,
    "free_sigma_frames": 6.0, "object_max_planes": 32, "delta_max_mm_with_parts": 4.5,
    "idle_bypass": True, "topology_stride": 4, "topology_span": 0, "topology_disp_tol": 0.015,
    "hold_keyframe_stride": 4, "free_keyframe_stride": 2,
    "keyframe_tol_mm": 2.0, "resolve_depth_mm": 0.5, "wrist_rows": None,
    "solver": {
        "samples_per_link": 256, "cluster_size": 16, "clusters_checked": 3,
        "parts_per_link": 4, "max_pen_rows": 96, "max_self_rows": 24,
        "iters_first": 14, "warmup_iters_first": 12, "iters": 6,
        "iters_far": 2, "iters_smooth": 2, "iters_smooth_clean": 2,
        "smooth_disp_tol": 0.012, "convergence": 2e-3, "qp_tol": 1e-6, "qp_ruiz": False,
    },
}


@dataclass
class HandPlan:
    """The hand stage's plan for both hands (fields below), which the body solve follows."""
    side_names: tuple[str, str]          # ("right", "left")
    fingers: np.ndarray                  # [T, 2, F] hand joint angles, hand joint order (HOIRobotConfig.hand_name)
    palm_in_part: np.ndarray             # [T, 2, 4, 4] palm pose in its contacted part's frame (real-size object)
    part: np.ndarray                     # [T, 2] int, contacted part index
    palm_free: np.ndarray                # [T, 2, 4, 4] free-hand palm target, robot world (scene-mapped, smoothed)
    blend: np.ndarray                    # [T, 2] palm-target weight: max(contact ramp, near ramp), 0..1
    contact: np.ndarray                  # [T, 2] contact ramp only, 0..1
    hand_spheres: np.ndarray             # [T, 2, S, 4] collision spheres (x, y, z, r) in the wrist-link frame
    solve_s: float                       # solve-only seconds (both hands)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------- wrist range
def wrist_row_planes(limits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows ``n . a <= b`` keeping the forearm direction in the wrist-yaw link frame, ``a = (cos y cos p,
    -sin y cos p, sin p)`` at wrist pitch ``p`` and yaw ``y``, inside the URDF limits ``[3, 2]`` (roll, pitch,
    yaw). Returns ``n [4, 3]``, ``b [4]`` and the rows that can bind ``[4]``: a pitch bound inside +-pi/2, and
    the yaw pair when the yaw range is under pi (where its two half-planes describe it)."""
    (p_lo, p_hi), (y_lo, y_hi) = limits[1], limits[2]
    n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [-np.sin(y_hi), -np.cos(y_hi), 0.0],
                  [np.sin(y_lo), np.cos(y_lo), 0.0]])
    b = np.array([np.sin(min(p_hi, np.pi / 2)), -np.sin(max(p_lo, -np.pi / 2)), 0.0, 0.0])
    yaw = bool(y_hi - y_lo < np.pi)
    return n, b, np.array([p_hi < np.pi / 2, p_lo > -np.pi / 2, yaw, yaw])


def wrist_angles(palm_R: np.ndarray, forearm: np.ndarray, mount_R: np.ndarray, frame: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Wrist pitch and yaw ``[T]`` (rad) of hand roots ``palm_R [T, 3, 3]`` mounted by ``mount_R`` (the root in
    the wrist's last link) on a forearm along ``forearm [T, 3]`` (unit, the elbow link's x axis): ``a = frame
    mount_R palm_R^T f`` read as :func:`wrist_row_planes`' ``a``. ``frame``: the wrist's canonical frame
    (:attr:`~extreme_motion_retargeting.robots.hoi_robot.WristChain.frame`; None: the identity, the G1 / H2
    roll, pitch, yaw wrist); "pitch" and "yaw" are then the angles of its second and third joint."""
    if frame is not None and not np.array_equal(frame, np.eye(3)):
        mount_R = np.asarray(frame) @ mount_R
    a = np.einsum("ij,tkj,tk->ti", mount_R, palm_R, forearm)
    return np.arcsin(np.clip(a[:, 2], -1.0, 1.0)), np.arctan2(-a[:, 1], a[:, 0])


# ---------------------------------------------------------------------- keyframes and interpolation
def keyframes(cls: np.ndarray, part: np.ndarray, feat_part: np.ndarray, feat_palm: np.ndarray, hold_stride: int,
              free_stride: int, tol: float) -> np.ndarray:
    """Increasing frames to solve. ``cls [T]``: FAR / NEAR / HELD; a change of ``cls`` or ``part`` makes
    keyframes on both sides of it. Within a span, each next keyframe is the farthest one, at most
    ``hold_stride`` (HELD) / ``free_stride`` frames on, whose straight line from the last one passes every
    frame in between within ``tol`` (m) for each point of the frame's features: ``feat_part [T, n, 3]`` on
    HELD frames, ``feat_palm [T, n, 3]`` on NEAR and FAR frames."""
    T = len(cls)
    brk = np.r_[True, (cls[1:] != cls[:-1]) | (part[1:] != part[:-1]), True]
    keys = [0]
    a = 0
    while a < T - 1:
        if brk[a + 1]:
            a += 1
            keys.append(a)
            continue
        end = a + 1 + int(np.argmax(brk[a + 2:])) if a + 2 <= T else a + 1
        c = int(cls[a])
        f = feat_part if c == HELD else feat_palm
        b = min(a + (hold_stride if c == HELD else free_stride), end)
        while b > a + 1:
            s = (np.arange(a + 1, b) - a) / (b - a)
            if np.max(np.linalg.norm(f[a + 1:b] - (f[a] + s[:, None, None] * (f[b] - f[a])), axis=-1)) <= tol:
                break
            b -= 1
        keys.append(b)
        a = b
    return np.asarray(keys, np.int64)


def interpolate(q: np.ndarray, keys: np.ndarray, held: np.ndarray, R_in: np.ndarray, o_in: np.ndarray,
                X: np.ndarray, *, pchip: bool = False) -> np.ndarray:
    """``q_solver [T, nq]`` with the frames between ``keys`` filled: fingers linearly (or monotone cubic
    Hermite when ``pchip``); the root on frames between two HELD keyframes (``held [T]``) as a pose in the
    part frame ``X [T, 4, 4]`` (slerp and lerp), elsewhere as the offset ``q[:, :6]`` from ``(R_in, o_in)``."""
    out = np.array(q, dtype=np.float64, copy=True)
    T = len(out)
    if len(keys) >= T:
        return out
    is_key = np.zeros(T, dtype=bool)
    is_key[keys] = True
    t = np.flatnonzero(~is_key)
    if not len(t):
        return out
    ib = np.searchsorted(keys, t)
    ia = ib - 1
    a, b = keys[ia], keys[ib]
    s = (t - a) / (b - a)
    use_pchip = pchip and len(keys) >= 4
    if use_pchip:
        out[t, 6:] = PchipInterpolator(keys, out[keys, 6:], axis=0)(t)
    else:
        out[t, 6:] = out[a, 6:] + s[:, None] * (out[b, 6:] - out[a, 6:])
    is_held = held[a] & held[b]
    if not is_held.all():
        tf, af, bf, sf = t[~is_held], a[~is_held], b[~is_held], s[~is_held]
        if use_pchip:
            out[tf, :6] = PchipInterpolator(keys, out[keys, :6], axis=0)(tf)
        else:
            out[tf, :6] = out[af, :6] + sf[:, None] * (out[bf, :6] - out[af, :6])
    if is_held.any():
        th, ah, bh, sh, iah = t[is_held], a[is_held], b[is_held], s[is_held], ia[is_held]
        uk, inv = np.unique(np.r_[ah, bh], return_inverse=True)
        n_h = len(th)
        ia_u, ib_u = inv[:n_h], inv[n_h:]
        Rw_u = R_in[uk] @ Rotation.from_euler("XYZ", out[uk, 3:6]).as_matrix()
        pw_u = o_in[uk] + np.einsum("tij,tj->ti", R_in[uk], out[uk, :3])
        Ry_u = np.einsum("tji,tjk->tik", X[uk, :3, :3], Rw_u)
        py_u = np.einsum("tji,tj->ti", X[uk, :3, :3], pw_u - X[uk, :3, 3])
        uspan, span_inv = np.unique(iah, return_inverse=True)
        first_occ = np.searchsorted(iah, uspan)
        dR_s = np.einsum("sji,sjk->sik", Ry_u[ia_u[first_occ]], Ry_u[ib_u[first_occ]])
        dvec_s = Rotation.from_matrix(dR_s).as_rotvec()
        Ry_t = Ry_u[ia_u] @ Rotation.from_rotvec(sh[:, None] * dvec_s[span_inv]).as_matrix()
        R_t = X[th, :3, :3] @ Ry_t
        py_t = py_u[ia_u] + sh[:, None] * (py_u[ib_u] - py_u[ia_u])
        p_t = X[th, :3, 3] + np.einsum("tij,tj->ti", X[th, :3, :3], py_t)
        out[th, :3] = np.einsum("tji,tj->ti", R_in[th], p_t - o_in[th])
        out[th, 3:6] = Rotation.from_matrix(np.einsum("tji,tjk->tik", R_in[th], R_t)).as_euler("XYZ")
    return out


def world_q(q: np.ndarray, R_in: np.ndarray, o_in: np.ndarray) -> np.ndarray:
    """``[T, 6 + n]`` floating-hand configurations (root translation, continuous axis-angle, joints) of solver
    states ``q [T, nq]`` posed in the frames ``(R_in, o_in)``."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import unwrap_rotvec

    Rw = R_in @ Rotation.from_euler("XYZ", q[:, 3:6]).as_matrix()
    tw = o_in + np.einsum("tij,tj->ti", R_in, q[:, :3])
    return np.concatenate([tw, unwrap_rotvec(Rotation.from_matrix(Rw).as_rotvec()), q[:, 6:]], 1)


def sg_filtered(q: np.ndarray, window: int, order: int) -> np.ndarray:
    """``q [T, d]`` through the solver's output Savitzky-Golay filter (window cut to the clip)."""
    T = len(q)
    win = min(int(window), T if T % 2 else T - 1)
    return savgol_filter(q, window_length=win, polyorder=order, axis=0, mode="interp") if win > order else q


# ---------------------------------------------------------------------- the stage
class HandStage:
    """The hand stage of ``two_stage`` (module docstring). ``cfg``: the method's settings (a mapping or an object
    with those attributes): ``hand``, ``object_parts`` / ``object_parts_arctic`` / ``object_parts_humoto``,
    ``object_max_planes``, ``delta_max_mm_with_parts``, the palm-target settings of ``hand_first``
    (``contact_ramp``, ``near_m``, ``far_m``, ``near_pos_sigma_frames``, ``near_rot_sigma_frames``,
    ``free_sigma_frames``) and the solve's (:data:`DEFAULTS`; None keeps the default)."""

    kind = "hand_stage"

    def __init__(self, robot: str, cfg: Any = None) -> None:
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
        from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver

        self.robot = robot
        self.cfg = {} if cfg is None else cfg
        self.hoi_cfg = HOIRobotConfig.load(robot)
        self.solver = FloatingHandSolver(
            self.setting("hand") or self.hoi_cfg.hand, object_parts=self.setting("object_parts"),
            object_parts_arctic=self.setting("object_parts_arctic"),
            object_parts_humoto=self.setting("object_parts_humoto"),
            max_planes=int(self.setting("object_max_planes")),
            delta_max_mm_with_parts=self.setting("delta_max_mm_with_parts"), release=False, robot=robot)
        self.joint_names = list(self.solver.hand.joint_names)
        self._chains: dict[str, Any] = {}
        self.wrist = {s: None if self.setting("wrist_rows") is False else self._wrist_rows(s) for s in SIDES}
        self._kp: Any = None
        self._prior: Any = None
        self._spheres: dict[str, Any] | None = None
        self._inputs: dict[str, Any] = {}

    def setting(self, key: str) -> Any:
        v = self.cfg.get(key) if isinstance(self.cfg, dict) else getattr(self.cfg, key, None)
        return DEFAULTS.get(key) if v is None else v

    # ------------------------------------------------------------------ solvers (built once, not timed)
    @property
    def retargeter(self) -> Any:
        """The keypoints method's retargeter with the stage's topology stride."""
        if self._kp is None:
            from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

            base = self.solver.pipeline.keypoints.settings
            solver_kw = {**DEFAULTS["solver"], **dict(self.setting("solver"))}
            st = replace(base, topology_stride=int(self.setting("topology_stride")),
                         topology_span=int(self.setting("topology_span")),
                         topology_disp_tol=float(self.setting("topology_disp_tol")), **solver_kw)
            self._kp = InteractionMeshRetargeter(self.solver.hand, st)
        return self._kp

    @property
    def initializer(self) -> Any:
        if self._prior is None:
            from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup

            self._prior = DexterousSetup(self.solver.hand, self.solver.objective).initializer
        return self._prior

    def release_programs(self) -> None:
        self.solver.release_programs()
        if self._kp is not None:
            self._kp.release()

    def wrist_chain(self, side: str) -> Any:
        """The side's :class:`~extreme_motion_retargeting.robots.hoi_robot.WristChain` (read once)."""
        if side not in self._chains:
            self._chains[side] = self.hoi_cfg.wrist_chain(side)
        return self._chains[side]

    def _wrist_rows(self, side: str) -> dict[str, np.ndarray] | None:
        """The side's wrist-range rows on the solver's ``u = Rxyz(e)^T g`` (``a = C u``), or None when none
        can bind. A wrist whose joints :meth:`HOIRobotConfig.wrist_chain` cannot read gets no rows when the
        setting is None (a warning) and a ValueError when it is True."""
        try:
            ch = self.wrist_chain(side)
        except ValueError as err:
            if self.setting("wrist_rows") is True:
                raise
            import warnings

            warnings.warn(f"two_stage: no wrist-range rows on {self.robot} ({err})", stacklevel=2)
            return None
        n, b, on = wrist_row_planes(ch.limits)
        if not on.any():
            return None
        Q = self.hoi_cfg.mount_transform(side)[:3, :3]
        C = Q @ self.hoi_cfg.hand_mirror if side == "left" else Q
        if not ch.canonical:
            C = ch.frame @ C
        return {"n": n @ C, "b": b, "on": on.astype(np.float64)}

    def forearm(self, clip: Any, side: str) -> np.ndarray:
        """``[T, 3]`` unit human forearm (elbow -> wrist) in the side's solve scene (mirrored for the left)."""
        b = clip.body
        f = b.positions[:, b.index(f"{side}_wrist")] - b.positions[:, b.index(f"{side}_elbow")]
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        return f @ MIRROR_X if side == "left" else f

    def wrist_outside(self, clip: Any, side: str, palm_R: np.ndarray, tol: float = 1e-3) -> float:
        """Share of frames whose palm rotation ``palm_R [T, 3, 3]`` (real world) has its wrist pitch or yaw
        relative to the human forearm more than ``tol`` (rad) outside the URDF box."""
        f = self.forearm(clip, side)
        ch = self.wrist_chain(side)
        pitch, yaw = wrist_angles(palm_R, f @ MIRROR_X if side == "left" else f,
                                  self.hoi_cfg.mount_transform(side)[:3, :3], ch.frame)
        lim = ch.limits
        out = (pitch < lim[1, 0] - tol) | (pitch > lim[1, 1] + tol) | (yaw < lim[2, 0] - tol) | (yaw > lim[2, 1] + tol)
        return float(out.mean())

    def wrist_inputs(self, side: str, R_in: np.ndarray, forearm: np.ndarray) -> dict[str, np.ndarray] | None:
        """:meth:`InteractionMeshRetargeter.solve_frames`' ``wrist`` rows for frames posed in ``R_in [F, 3, 3]``."""
        w = self.wrist[side]
        if w is None:
            return None
        F = len(R_in)
        return {"n": np.broadcast_to(w["n"], (F, 4, 3)), "b": np.broadcast_to(w["b"], (F, 4)),
                "g": np.einsum("tji,tj->ti", R_in, forearm), "on": np.broadcast_to(w["on"], (F, 4))}

    # ------------------------------------------------------------------ one hand
    def _inputs_of(self, clip: Any, side: str) -> dict[str, Any]:
        """The side's solve inputs (preparation, not solve time), kept for :meth:`refit` on the same clip."""
        from extreme_motion_retargeting.tasks.dexterous.pipeline import cavity_plug

        key = (id(clip), side)
        cached = self._inputs.get(key)
        if cached is not None and cached[0] is clip:
            return cached[1]
        if len(self._inputs) >= 16:
            self._inputs.pop(next(iter(self._inputs)))
        kp = self.retargeter
        st = kp.settings
        dex = clip.dexterous[side]
        ep = dex.episode
        obj = self.solver.object(clip, side)
        if obj is None:
            raise ValueError(f"hand stage: clip {getattr(clip, 'name', '?')} has no convex parts for its object "
                             "(object_parts / object_parts_arctic / object_parts_humoto)")
        plug = cavity_plug(dex, obj, float(st.cavity_plug_mm)) if st.cavity_plug_mm >= 0 else None
        L = np.asarray(dex.hand.keypoints, np.float64)
        mesh = list(ep.object_bodies) if ep.object_bodies else ep.object_mesh
        R_in, o_in = kp.keypoint_palm_frames(L)
        out = {"L": L, "mesh": mesh, "poses": ep.object_poses, "fps": float(dex.hand.fps),
               "parts": obj if plug is None or plug[0] is None else plug[0], "R_in": R_in, "o_in": o_in,
               "samples": kp.object_sample_sets(L, mesh, ep.object_poses)}
        self._inputs[key] = (clip, out)
        return out

    def _part_frames(self, clip: Any, side: str, part: np.ndarray) -> np.ndarray:
        """``[T, 4, 4]`` the part ``part [T]`` in the side's solve scene (the left one's mirrored)."""
        X = clip.part_poses()[np.arange(len(part)), part]
        if side == "left":
            W = np.eye(4)
            W[:3, :3] = MIRROR_X
            X = W @ X @ W
        return X

    def _free_hand(self, clip: Any, side: str) -> tuple[np.ndarray, dict[str, float]]:
        """The idle-hand trajectory ``[T, 6 + n]``: strided object-free interaction-mesh solve + PCHIP."""
        from types import SimpleNamespace

        dex = clip.dexterous[side]
        kp = self.retargeter
        st = kp.settings
        L = np.asarray(dex.hand.keypoints, np.float64)
        T = len(L)
        fps = float(dex.hand.fps)
        t0 = time.perf_counter()
        R_in, o_in = kp.keypoint_palm_frames(L)
        Kh = np.einsum("tji,tnj->tni", R_in, L - o_in[:, None])
        z_cls = np.zeros(T, dtype=np.int64)
        keys = keyframes(z_cls, z_cls, Kh, Kh, 6, 6, 8e-3)
        dummy_poses = np.tile(np.eye(4), (T, 1, 1))
        dummy_parts = SimpleNamespace(
            equations=np.full((1, 1, 4), -1e3), rotations=np.tile(np.eye(3), (T, 1, 1)),
            origins=np.full((T, 3), 100.0), plane_widths=np.full((1, 1), np.inf), per_part=False)
        data = kp.frame_data(L, None, dummy_poses, dummy_parts, fps, palm_frame=(R_in, o_in),
                             frames=keys, samples=[(np.zeros((0, 3)), dummy_poses)])
        data["fr"]["part_ok"][:] = 0.0
        res = kp.solve_frames(data)
        q = np.zeros((T, 6 + kp.model.n_joints))
        q[keys] = res["q"]
        if len(keys) < T:
            q = interpolate(q, keys, np.zeros(T, bool), R_in, o_in, dummy_poses, pchip=True)
        wq = world_q(q, R_in, o_in)
        f_win = max(int(st.output_sg_window), 13) if st.output_sg_window > 1 else st.output_sg_window
        out = np.concatenate([sg_filtered(wq[:, :6], st.output_sg_window, st.output_sg_order),
                              sg_filtered(wq[:, 6:], f_win, st.output_sg_order)], 1)
        c_s = float(res["compile_s"])
        return out, {"solve_s": time.perf_counter() - t0 - c_s, "compile_s": c_s}

    def _solve_side(self, clip: Any, side: str, cls: np.ndarray, part: np.ndarray
                    ) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
        kp = self.retargeter
        st = kp.settings
        inp = self._inputs_of(clip, side)
        L, R_in, o_in = inp["L"], inp["R_in"], inp["o_in"]
        T = len(L)
        X = self._part_frames(clip, side, part)
        forearm = self.forearm(clip, side) if self.wrist[side] is not None else None
        held = cls == HELD
        multi_part = len(clip.parts) > 1
        timing = {"select_s": 0.0, "topology_s": 0.0, "scan_s": 0.0, "check_s": 0.0, "interp_s": 0.0,
                  "filter_s": 0.0, "compile_s": 0.0}
        key_edges: list | None = None

        def solve(frames: np.ndarray, q_warm: np.ndarray | None = None,
                  warm: np.ndarray | None = None, reuse_edges: list | None = None) -> tuple[np.ndarray, np.ndarray, list]:
            data = kp.frame_data(L, inp["mesh"], inp["poses"], inp["parts"], inp["fps"], frames=frames,
                                 samples=inp["samples"], reuse_edges=reuse_edges)
            timing["topology_s"] += data["topology_s"]
            if q_warm is not None:
                data["fr"]["first"][:] = 0.0
                data["fr"]["w_smooth"][:] = st.smooth_weight * (st.reference_fps / inp["fps"]) ** 2
            rows = None if forearm is None else self.wrist_inputs(side, R_in[frames], forearm[frames])
            res = kp.solve_frames(data, wrist=rows, q_warm=q_warm, warm=warm)
            timing["scan_s"] += res["scan_s"]
            timing["compile_s"] += res["compile_s"]
            self.last_iters = res["n2"]
            return res["q"], 1e-3 * res["pen_mm"], data["delaunay_edges"]

        t0 = time.perf_counter()
        hold_st = int(self.setting("hold_keyframe_stride"))
        free_st = int(self.setting("free_keyframe_stride"))
        if hold_st == 1 and free_st == 1:
            keys = np.arange(T, dtype=np.int64)
        else:
            Kp = np.einsum("tji,tnj->tni", X[:, :3, :3], L - X[:, None, :3, 3])
            Kh = np.einsum("tji,tnj->tni", R_in, L - o_in[:, None])
            keys = keyframes(cls, part, Kp, Kh, hold_st, free_st, 1e-3 * float(self.setting("keyframe_tol_mm")))
            if multi_part and held.any():
                hd = held.copy()
                for d_i in (1, 2):
                    hd[:-d_i] |= held[d_i:]
                    hd[d_i:] |= held[:-d_i]
                keys = np.union1d(keys, np.flatnonzero(hd))
        timing["select_s"] = time.perf_counter() - t0
        q = np.zeros((T, 6 + kp.model.n_joints))
        q[keys], key_depth, key_edges = solve(keys)
        key_iters = float(np.mean(self.last_iters))
        n_resolved = 0
        if len(keys) < T:
            t0 = time.perf_counter()
            q = interpolate(q, keys, held, R_in, o_in, X, pchip=True)
            timing["interp_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            is_key = np.zeros(T, dtype=bool)
            is_key[keys] = True
            cand = np.flatnonzero(~is_key & (cls != FAR))
            c_s = 0.0
            bad = np.zeros(0, np.int64)
            if len(cand):
                d_key = np.maximum(key_depth, 0.0)
                depth_c, c_s = kp.frame_depths(kp.part_planes(inp["parts"], R_in[cand], o_in[cand], cand), q[cand])
                after = np.searchsorted(keys, cand)
                ref = np.minimum(d_key[after - 1], d_key[after])
                limit = np.minimum(ref + 1e-3 * float(self.setting("resolve_depth_mm")), 4.0e-3)
                bad = cand[depth_c > limit]
            timing["compile_s"] += c_s
            timing["check_s"] = time.perf_counter() - t0 - c_s
            if len(bad):
                bad_spans = np.unique(np.searchsorted(keys, bad))
                span_frames = np.unique(np.concatenate([np.arange(keys[i - 1] + 1, keys[i] + 1) for i in bad_spans]))
                n_resolved = int(np.sum(~is_key[span_frames]))
                run_start = np.r_[True, np.diff(span_frames) > 1]
                q_warm = np.zeros((len(span_frames), q.shape[1]))
                q_warm[run_start] = q[span_frames[run_start] - 1]
                q[span_frames] = solve(span_frames, q_warm=q_warm, warm=run_start.astype(np.float64),
                                       reuse_edges=key_edges)[0]
        t0 = time.perf_counter()
        wq = world_q(q, R_in, o_in)
        target_f_win = 9 if multi_part else 13
        f_win = max(int(st.output_sg_window), target_f_win) if st.output_sg_window > 1 else st.output_sg_window
        out = np.concatenate([sg_filtered(wq[:, :6], st.output_sg_window, st.output_sg_order),
                              sg_filtered(wq[:, 6:], f_win, st.output_sg_order)], 1)
        timing["filter_s"] = time.perf_counter() - t0
        timing["solve_s"] = sum(v for k, v in timing.items() if k != "compile_s")
        return out, timing, {"solved_frames": int(len(keys)), "resolved_frames": n_resolved,
                             "frames": int(T), "key_iters_mean": key_iters}

    # ------------------------------------------------------------------ both hands
    def solve(self, clip: Any, scene: Any) -> HandPlan:
        """The :class:`HandPlan` of ``clip`` (an ``HOIInput``) under the scene map ``scene``."""
        from extreme_motion_retargeting.tasks.hoi.floating import contacted_part

        T = clip.num_frames
        idx = np.arange(T)
        ramp, near_m, far_m = int(self.setting("contact_ramp")), float(self.setting("near_m")), float(self.setting("far_m"))
        parts = clip.part_poses()
        fingers = np.zeros((T, 2, len(self.joint_names)))
        palm_in_part = np.zeros((T, 2, 4, 4))
        palm_free = np.zeros((T, 2, 4, 4))
        part = np.zeros((T, 2), np.int64)
        blend = np.zeros((T, 2))
        contact = np.zeros((T, 2))
        solve_s = compile_s = 0.0
        diag: dict[str, Any] = {}
        self.last_q: dict[str, np.ndarray] = {}
        for k, side in enumerate(SIDES):
            t0 = time.perf_counter()
            mask = np.asarray(clip.contact_frames[side], bool)
            c = contact_blend(mask, ramp)
            a = np.maximum(c, distance_blend(hand_object_distance(clip, side, c < 1.0, far_m), near_m, far_m))
            idle = bool(self.setting("idle_bypass")) and not mask.any() and not (a > 0).any()
            cls = np.where(mask, HELD, np.where(a > 0, NEAR, FAR))
            human_palm = clip.dexterous[side].hand.keypoints[:, 0]
            pre_part = contacted_part(clip, side, human_palm @ MIRROR_X if side == "left" else human_palm)
            plan_s = time.perf_counter() - t0
            if idle:
                q, timing = self._free_hand(clip, side)
                sd: dict[str, Any] = {"idle": True, "solved_frames": 0, "resolved_frames": 0, "frames": T}
            else:
                q, timing, sd = self._solve_side(clip, side, cls, pre_part)
                sd["idle"] = False
            t0 = time.perf_counter()
            self.last_q[side] = q
            P = palm_from_floating(q)
            P = mirror_pose(P, self.hoi_cfg.hand_mirror) if side == "left" else P
            if self.wrist[side] is not None and not idle:
                diag[f"{side}_wrist_outside_frac"] = self.wrist_outside(clip, side, P[:, :3, :3])
            part[:, k] = contacted_part(clip, side, P[:, :3, 3])
            P = smooth_off_contact(P, mask, ramp, float(self.setting("near_pos_sigma_frames")),
                                   float(self.setting("near_rot_sigma_frames")))
            fingers[:, k] = q[:, 6:]
            contact[:, k], blend[:, k] = c, a
            palm_in_part[:, k] = np.linalg.inv(parts[idx, part[:, k]]) @ P
            palm_free[:, k] = scene.poses(smooth_poses(P, float(self.setting("free_sigma_frames"))))
            plan_s += time.perf_counter() - t0
            solve_s += timing["solve_s"] + plan_s
            compile_s += timing["compile_s"]
            diag.update({f"{side}_{key}": v for key, v in sd.items()})
            diag.update({f"{side}_{key}": float(v) for key, v in timing.items() if key != "compile_s"})
            diag[f"{side}_plan_s"] = plan_s
        t0 = time.perf_counter()
        spheres = self.hand_spheres(fingers)
        diag["spheres_s"] = time.perf_counter() - t0
        solve_s += diag["spheres_s"]
        diag["compile_s"] = compile_s
        diag["wrist_rows"] = {s: self.wrist[s] is not None for s in SIDES}
        return HandPlan(side_names=SIDES, fingers=fingers, palm_in_part=palm_in_part, part=part, palm_free=palm_free,
                        blend=blend, contact=contact, hand_spheres=spheres, solve_s=solve_s, diagnostics=diag)

    # ------------------------------------------------------------------ fingers-only refit
    def refit(self, clip: Any, plan: HandPlan, palm_achieved: np.ndarray, mask: np.ndarray,
              part_poses: np.ndarray | None = None) -> np.ndarray:
        """``[T, 2, F]`` the plan's fingers, solved again on the frames ``mask [T, 2]`` with the palm held at
        ``palm_achieved [T, 2, 4, 4]`` (robot world, on the parts ``part_poses [T, P, 4, 4]``; default: the
        clip's). The palm is carried to the hand's scene through its contacted part, ``X_part,h X_part,r^-1
        palm``, and the solve's root offset bounded to 0; each frame starts from, and is smoothed toward, the
        plan's fingers. Frames outside ``mask`` keep the plan's fingers."""
        kp = self.retargeter
        st = kp.settings
        out = np.array(plan.fingers, dtype=np.float64, copy=True)
        human = clip.part_poses()
        robot_parts = human if part_poses is None else np.asarray(part_poses, np.float64)
        self.last_refit = {"solve_s": 0.0, "compile_s": 0.0}
        for k, side in enumerate(SIDES):
            frames = np.flatnonzero(np.asarray(mask)[:, k])
            if not len(frames):
                continue
            inp = self._inputs_of(clip, side)
            t0 = time.perf_counter()
            pk = np.asarray(plan.part)[frames, k]
            palm = human[frames, pk] @ np.linalg.inv(robot_parts[frames, pk]) @ np.asarray(palm_achieved)[frames, k]
            if side == "left":
                palm = mirror_pose(palm, self.hoi_cfg.hand_mirror)
            T = len(inp["L"])
            R_in, o_in = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
            R_in[frames], o_in[frames] = palm[:, :3, :3], palm[:, :3, 3]
            data = kp.frame_data(inp["L"], inp["mesh"], inp["poses"], inp["parts"], inp["fps"],
                                 palm_frame=(R_in, o_in), frames=frames, samples=inp["samples"])
            data["fr"]["first"][:] = 0.0
            data["fr"]["w_smooth"][:] = st.smooth_weight * (st.reference_fps / inp["fps"]) ** 2
            F = len(frames)
            lo = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_lower)], (F, 1))
            hi = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_upper)], (F, 1))
            q_warm = np.concatenate([np.zeros((F, 6)), np.clip(out[frames, k], lo[:, 6:], hi[:, 6:])], 1)
            res = kp.solve_frames(data, lo=lo, hi=hi, q_warm=q_warm, warm=np.ones(F))
            out[frames, k] = res["q"][:, 6:]
            self.last_refit["solve_s"] += time.perf_counter() - t0 - res["compile_s"]
            self.last_refit["compile_s"] += res["compile_s"]
            self.last_refit[side] = {"frames": frames, "palm": palm, "root_offset": res["q"][:, :6]}
        return out

    def hand_depths(self, clip: Any, side: str, frames: np.ndarray, palms: np.ndarray, fingers: np.ndarray
                    ) -> np.ndarray:
        """``[F]`` deepest penetration (m) into the object, as the solve measures it, of the side's hand with its
        root at ``palms [F, 4, 4]`` (the side's solve scene: the left one mirrored) and joint angles
        ``fingers [F, n]`` on the clip frames ``frames``."""
        kp = self.retargeter
        inp = self._inputs_of(clip, side)
        frames = np.asarray(frames, np.int64)
        planes = kp.part_planes(inp["parts"], palms[:, :3, :3], palms[:, :3, 3], frames)
        q = np.concatenate([np.zeros((len(frames), 6)), fingers], 1)
        return kp.frame_depths(planes, q, sum(len(loc) for loc, _ in inp["samples"]))[0]

    # ------------------------------------------------------------------ collision spheres
    @staticmethod
    def _fk_tables(kin: Any) -> dict[str, Any]:
        """The numpy forward-kinematics tables of a hand's :class:`~extreme_motion_retargeting.robots.urdf_fk.
        KinematicTree` (:meth:`hand_spheres`): joint origins and axes, each joint's source column (URDF mimic:
        multiplier and offset; a polynomial coupling, RP Hand's: its coefficients), parents and the base link."""
        origin = kin._origin.numpy()
        axis = kin._axis.numpy()
        kind = kin._kind.numpy()
        rev = np.flatnonzero(kind == 1)
        ar = axis[rev]
        aaT = ar[:, :, None] * ar[:, None, :]
        z = np.zeros(len(rev))
        skew_a = np.stack([np.stack([z, -ar[:, 2], ar[:, 1]], -1), np.stack([ar[:, 2], z, -ar[:, 0]], -1),
                           np.stack([-ar[:, 1], ar[:, 0], z], -1)], -2)
        return {
            "origin_R": origin[:, :3, :3], "origin_p": origin[:, :3, 3], "axis": axis,
            "src": kin._src.numpy(), "mult": kin._mult.numpy(), "offset": kin._offset.numpy(),
            "poly_row": kin._poly_row.numpy(), "poly_src": kin._poly_src.numpy(), "poly_coef": kin._poly_coef.numpy(),
            "kind": kind, "rev": rev, "aaT": aaT, "skew_a": skew_a, "pris": np.flatnonzero(kind == 2),
            "parent": kin._parent.numpy().tolist(),
            "base_idx": kin.link_index[kin.base_link] if kin.base_link != kin.root_link else 0,
        }

    @staticmethod
    def _fk_np(fk: dict[str, Any], theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Link rotations ``[B, J + 1, 3, 3]`` and positions ``[B, J + 1, 3]`` in the base link's frame at the
        actuated angles ``theta [B, F]`` (followers by their mimic or polynomial law)."""
        B = len(theta)
        qj = theta[:, fk["src"]] * fk["mult"] + fk["offset"]
        if len(fk["poly_row"]):
            x = theta[:, fk["poly_src"]]
            coef = fk["poly_coef"]
            val = np.broadcast_to(coef[:, -1], x.shape).copy()
            for k in range(coef.shape[1] - 2, -1, -1):  # Horner, as KinematicTree.joint_values
                val = val * x + coef[:, k]
            qj[:, fk["poly_row"]] = val
        J = len(fk["parent"])
        R_loc = np.broadcast_to(fk["origin_R"], (B, J, 3, 3)).copy()
        p_loc = np.broadcast_to(fk["origin_p"], (B, J, 3)).copy()
        rev = fk["rev"]
        if len(rev):
            ang = qj[:, rev]
            co, si = np.cos(ang)[..., None, None], np.sin(ang)[..., None, None]
            R_mot = co * np.eye(3) + (1.0 - co) * fk["aaT"] + si * fk["skew_a"]
            R_loc[:, rev] = fk["origin_R"][rev] @ R_mot
        pris = fk["pris"]
        if len(pris):
            p_loc[:, pris] = fk["origin_p"][pris] + (fk["origin_R"][pris] @ (fk["axis"][pris] * qj[:, pris, None])[..., None])[..., 0]
        R_all = np.empty((B, J + 1, 3, 3))
        p_all = np.empty((B, J + 1, 3))
        R_all[:, 0] = np.eye(3)
        p_all[:, 0] = 0.0
        for j, par in enumerate(fk["parent"]):
            Rp = R_all[:, par]
            R_all[:, j + 1] = Rp @ R_loc[:, j]
            p_all[:, j + 1] = p_all[:, par] + (Rp @ p_loc[:, j, :, None])[..., 0]
        if fk["base_idx"] != 0:
            bi = fk["base_idx"]
            Rb_T = np.swapaxes(R_all[:, bi], -1, -2)
            p_all = (Rb_T[:, None] @ (p_all - p_all[:, bi : bi + 1])[..., None])[..., 0]
            R_all = Rb_T[:, None] @ R_all
        return R_all, p_all

    def _sphere_data(self) -> dict[str, Any]:
        """Per side the hand's spheres from the robot's sphere set: the palm's (fixed in the wrist-yaw link) and
        each hand link's (centres in the link frame, link index in the side's hand model). The sphere set names
        the links as the robot does (:meth:`HOIRobotConfig.hand_name`: RP Hand's ``rh_`` / ``lh_`` prefixes).
        A hand with its own left URDF (``left_hand``, RP Hand) gets that URDF's kinematics for its left side
        (``fk_left``, the actuated angles in the right hand's joint order); otherwise the left hand is the
        right one mirrored."""
        if self._spheres is not None:
            return self._spheres
        import torch
        import yaml

        from extreme_motion_retargeting.robots import RobotHand
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, resolve_sphere_source

        text = resolve_sphere_source(HumanoidConfig.load(self.robot).sphere_source()).read_text(encoding="utf-8")
        data = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        spheres, meta = data["collision_spheres"], data.get("meta", {}).get("hand_links", {})
        hand = RobotHand.from_config(self.solver.hand_name, dtype=torch.float64)
        kin = hand.kinematics
        out: dict[str, Any] = {"hand": hand, "fk": self._fk_tables(kin)}
        link_names = {"right": list(hand.link_names), "left": list(hand.link_names)}
        if self.hoi_cfg.own_left():
            from extreme_motion_retargeting.robots.urdf_fk import KinematicTree

            left = KinematicTree.from_urdf(self.hoi_cfg.hand_urdf_path("left"), base_link=kin.base_link,
                                           dtype=torch.float64, coupling=hand.config.joint_coupling)
            fk_left = self._fk_tables(left)
            missing = sorted(set(left.joint_names) ^ set(kin.joint_names))
            if missing:
                raise ValueError(f"{self.robot}: the left hand URDF's actuated joints differ from the right one's: {missing}")
            fk_left["theta_cols"] = np.array([list(kin.joint_names).index(n) for n in left.joint_names])
            out["fk_left"] = fk_left
            link_names["left"] = list(left.link_names)
        for side in SIDES:
            mp = self.hoi_cfg.mount_parent(side)
            n_palm = int(meta.get(mp, {}).get("spheres", 0))
            palm = spheres.get(mp, [])[len(spheres.get(mp, [])) - n_palm:]
            link, local, radius = [], [], []
            for i, name in enumerate(link_names[side]):
                for s in spheres.get(self.hoi_cfg.hand_name(name, side), []):
                    link.append(i)
                    local.append(s["center"])
                    radius.append(s["radius"])
            out[side] = {"palm": np.array([[*s["center"], s["radius"]] for s in palm], np.float64).reshape(-1, 4),
                         "link": np.asarray(link, np.int64), "local": np.asarray(local, np.float64).reshape(-1, 3),
                         "radius": np.asarray(radius, np.float64),
                         "mount": self.hoi_cfg.mount_transform(side)}
        self._spheres = out
        return out

    def hand_spheres(self, fingers: np.ndarray) -> np.ndarray:
        """``[T, 2, S, 4]`` the hands' collision spheres ``(x, y, z, r)`` in their wrist-yaw (mount-parent) link
        frames at joint angles ``fingers [T, 2, F]``: the palm's, then the hand links'. A side with fewer
        spheres repeats its last one (``diagnostics``-free; :meth:`sphere_counts` gives the real counts)."""
        data = self._sphere_data()
        fk = data["fk"]
        fingers = np.asarray(fingers, np.float64)
        T = len(fingers)
        theta = np.swapaxes(fingers, 0, 1).reshape(2 * T, fingers.shape[2])
        R_all, p_all = self._fk_np(fk, theta)
        R_all = R_all.reshape((2, T) + R_all.shape[1:])
        p_all = p_all.reshape((2, T) + p_all.shape[1:])
        m_diag = np.diag(self.hoi_cfg.hand_mirror)
        m_rot = np.outer(m_diag, m_diag)
        S = max(len(data[s]["palm"]) + len(data[s]["link"]) for s in SIDES)
        out = np.empty((T, 2, S, 4), dtype=np.float64)
        for k, side in enumerate(SIDES):
            d = data[side]
            Rl, pl = R_all[k], p_all[k]
            if side == "left" and "fk_left" in data:  # the vendor's own left hand: its own kinematics, nothing mirrored
                fl = data["fk_left"]
                Rl, pl = self._fk_np(fl, fingers[:, k][:, fl["theta_cols"]])
            elif side == "left":
                Rl = Rl * m_rot
                pl = pl * m_diag
            M = d["mount"]
            Rw_l = M[:3, :3] @ Rl
            pw_l = (M[:3, :3] @ pl[..., None])[..., 0] + M[:3, 3]
            lk = d["link"]
            c = np.einsum("tsij,sj->tsi", Rw_l[:, lk], d["local"]) + pw_l[:, lk]
            np_k, nl_k = len(d["palm"]), len(lk)
            if np_k:
                out[:, k, :np_k] = d["palm"]
            out[:, k, np_k : np_k + nl_k, :3] = c
            out[:, k, np_k : np_k + nl_k, 3] = d["radius"]
            if np_k + nl_k < S:
                out[:, k, np_k + nl_k :] = out[:, k, np_k + nl_k - 1 : np_k + nl_k]
        return out

    def sphere_counts(self) -> dict[str, int]:
        """The real sphere count per side of :meth:`hand_spheres` (the rest repeat the last sphere)."""
        data = self._sphere_data()
        return {s: int(len(data[s]["palm"]) + len(data[s]["link"])) for s in SIDES}


__all__ = ["DEFAULTS", "SIDES", "HandPlan", "HandStage", "interpolate", "keyframes", "wrist_angles",
           "wrist_row_planes", "world_q"]
