"""Head-phase placement, head-object clearance and body-object Laplacian topology for HOI.

Mixin :class:`HeadAvoidanceMixin` encapsulates the geometric stages that adjust a held object's
placement relative to the robot body and head:

* robot head geometry and slab decomposition (:func:`robot_head`, :func:`head_slabs`,
  :func:`reduce_head_pieces`; the mixin's :meth:`_head_model` / :meth:`_reduce_head_hull` use them);
* head-phase rotation and placement (:meth:`head_turn`, :meth:`head_offset`, :meth:`head_clear`,
  :meth:`head_repush`, :meth:`head_push`);
* body-object Laplacian interaction-mesh placement (:meth:`topology_offset`, :meth:`lift_weight`).
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from extreme_motion_retargeting.solvers.block_programs import RowProgram
from extreme_motion_retargeting.tasks.hoi.floating import parts_setting
from extreme_motion_retargeting.tasks.hoi.object_stage import (
    distance_blend,
    hull_points,
    lowest_vertices,
    moved,
    support_heights,
)
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
from extreme_motion_retargeting.tasks.hoi.types import HOIInput

_HEAD_PIECE_HULLS: OrderedDict[tuple[int, tuple[int, ...], bytes], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MAX_HEAD_PIECE_HULLS = 128


def _interp_frames(sub: np.ndarray, values: np.ndarray, total: int) -> np.ndarray:
    t = np.arange(total, dtype=np.int64)
    i1 = np.clip(np.searchsorted(sub, t, side="right"), 1, len(sub) - 1)
    i0 = i1 - 1
    alpha = ((t - sub[i0]) / (sub[i1] - sub[i0])).reshape((total,) + (1,) * (values.ndim - 1))
    return (1.0 - alpha) * values[i0] + alpha * values[i1]


def _farthest_hull_subset(hv: np.ndarray, n_keep: int) -> np.ndarray:
    hx = np.ascontiguousarray(hv[:, 0], dtype=np.float64)
    hy = np.ascontiguousarray(hv[:, 1], dtype=np.float64)
    hz = np.ascontiguousarray(hv[:, 2], dtype=np.float64)
    dx, dy, dz = np.empty_like(hx), np.empty_like(hy), np.empty_like(hz)
    d2, d2min = np.empty_like(hx), np.empty_like(hx)
    keep = np.empty(n_keep, dtype=np.intp)

    def dist2_into(px: float, py: float, pz: float, out: np.ndarray) -> None:
        np.subtract(hx, px, out=dx)
        np.multiply(dx, dx, out=out)
        np.subtract(hy, py, out=dy)
        np.multiply(dy, dy, out=dy)
        np.add(out, dy, out=out)
        np.subtract(hz, pz, out=dz)
        np.multiply(dz, dz, out=dz)
        np.add(out, dz, out=out)

    dist2_into(float(hx.mean()), float(hy.mean()), float(hz.mean()), d2)
    idx = int(d2.argmax())
    keep[0] = idx
    dist2_into(float(hx[idx]), float(hy[idx]), float(hz[idx]), d2min)
    for k in range(1, n_keep):
        idx = int(d2min.argmax())
        keep[k] = idx
        dist2_into(float(hx[idx]), float(hy[idx]), float(hz[idx]), d2)
        np.minimum(d2min, d2, out=d2min)
    return hv[keep]


def _head_piece_hull(v: np.ndarray, n_keep: int) -> tuple[np.ndarray, np.ndarray]:
    vc = np.ascontiguousarray(v, dtype=np.float64)
    key = (n_keep, vc.shape, hashlib.blake2b(memoryview(vc).cast("B"), digest_size=16).digest())
    cached = _HEAD_PIECE_HULLS.get(key)
    if cached is not None:
        _HEAD_PIECE_HULLS.move_to_end(key)
        return cached
    from scipy.spatial import ConvexHull

    hv = vc[ConvexHull(vc).vertices]
    if len(hv) > n_keep:
        hv = _farthest_hull_subset(hv, n_keep)
    hull = ConvexHull(hv)
    res = (hv[hull.vertices], hull.equations)
    _HEAD_PIECE_HULLS[key] = res
    if len(_HEAD_PIECE_HULLS) > _MAX_HEAD_PIECE_HULLS:
        _HEAD_PIECE_HULLS.popitem(last=False)
    return res


TOPO_LINKS = (
    ("pelvis", None),
    ("spine3", "torso_link"),
    ("head", "head"),
    ("left_shoulder", "left_shoulder_roll_link"),
    ("right_shoulder", "right_shoulder_roll_link"),
    ("left_elbow", "left_elbow_link"),
    ("right_elbow", "right_elbow_link"),
    ("left_hip", "left_hip_roll_link"),
    ("right_hip", "right_hip_roll_link"),
    ("left_knee", "left_knee_link"),
    ("right_knee", "right_knee_link"),
    ("left_ankle", "left_ankle_roll_link"),
    ("right_ankle", "right_ankle_roll_link"),
)


class HeadAvoidanceMixin:
    """Head geometry, head-phase clearance and body-object topology methods of :class:`HOIPipeline`."""

    TOPO_LINKS = TOPO_LINKS

    def _head_model(self, torso: str) -> None:
        """The robot head of :func:`robot_head` (``head_slabs`` pieces) and its MuJoCo model (the floating
        hands' overlap check takes it instead of compiling its own)."""
        self._head, self._mj = robot_head(self.robot, torso, int(self.config["head_slabs"]))

    def _reduce_head_hull(self) -> None:
        """The head barrier's pieces on ``head_robot_hull_points`` vertices each (:func:`reduce_head_pieces`)."""
        n = self.config["head_robot_hull_points"]
        if self._head is not None and n is not None:
            self._head = reduce_head_pieces(self._head, int(n))

    def head_offset(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray, q: np.ndarray, capped: bool = True
                    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Head phases (the human's object within ``head_near_m`` of the head joint, ramped to
        ``head_far_m``): the extra object offset ``[T, 3]`` that puts the object where the human's is
        relative to the head, scaled (robot head point = the head geom centre, as the evaluator's
        head distance), then pushed out of the head's convex hull to ``head_clearance_m`` (the head in
        the object barrier). ``q``: a per-frame body solution (the robot head pose)."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        cfg = self.config
        if self._head is None:
            return None, {}
        b = clip.body
        ho = clip.object_poses[:, :3, 3]
        hh = b.positions[:, b.index("head")]
        dist = np.linalg.norm(ho - hh, axis=1)
        w = distance_blend(dist, float(cfg["head_near_m"]), float(cfg["head_far_m"]))
        if w.max() <= 0:
            return None, {}
        Tt, Hr = self.head_frames(q)
        s = scene.scale
        if cfg["head_anchor"] == "eyes":  # the human's eyes onto the robot's eye point (the head joint sits at the skull
            # base, behind and below the eyes; the robot head point is its geom centre)
            eh = b.positions[:, b.indices(["left_eye_smplhf", "right_eye_smplhf"])].mean(1)
            er = np.einsum("tij,j->ti", Tt[:, :3, :3], self._head["eye"]) + Tt[:, :3, 3]
            turned = getattr(self, "_turn_R", None) is not None
            if turned:  # the object was turned about the head joint (head_turn): the eyes with it
                eh = np.einsum("tij,tj->ti", self._turn_R, eh - hh) + hh
            off_h = s * (ho - eh)
            if not turned:
                # the offset in the head's frame: the human's head pitches and turns, the robot's (no neck) turns
                # with the torso; the object's position relative to the face follows the robot head (its
                # orientation stays the human's)
                off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
                Rh = b.rotations[:, b.index("head")]
                Rd = np.einsum("tij,jk,tlk->til", Tt[:, :3, :3], off.T, Rh)  # robot head (spine3 frame) x human head^T
                off_h = np.einsum("tij,tj->ti", Rd, off_h)
            target = er + off_h
        else:
            target = Hr + s * (ho - hh)
        dh = w[:, None] * (target - (ho + delta))
        cap = float(cfg["head_max_offset_m"]) if capped else np.inf  # the arm's reach limits how far the object may move
        nrm = np.linalg.norm(dh, axis=1, keepdims=True)
        dh = dh * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))
        dh = gaussian_filter1d(dh, float(cfg["head_sigma_frames"]), axis=0, mode="nearest")
        # the head in the object barrier: push the object out of the head. The evaluator charges head points
        # inside the object (an open cup's cavity filled) as well as the object inside the head, so the convex
        # hulls are kept apart: separating-axis test over the face normals of both hulls (a lower bound of
        # the true gap, so conservative), linear in the push
        shift = self.head_clear(clip, Tt, Hr, delta + dh, w > 0)
        nsh = np.linalg.norm(shift, axis=1)
        if nsh.max() > float(cfg["head_max_push_m"]) or float(np.median(nsh[w > 0.5] if (w > 0.5).any() else nsh)) > \
                float(cfg["head_fit_median_m"]):  # a few frames may need a long push (eyeglasses going on), most not
            # the object cannot sit at the robot's head as at the human's: keep the stage-1 placement,
            # only cleared of the head (the stage-1 object can be inside it)
            n_skip = float(np.median(nsh[w > 0.5]) if (w > 0.5).any() else nsh.max())
            clear0 = self.head_clear(clip, Tt, Hr, delta, w > 0)
            diag0 = {"head_relation": f"skipped: the head barrier needs a {1e3 * n_skip:.0f} mm shift (median), "
                                      f"{1e3 * float(nsh.max()):.0f} mm (max)",
                     "head_phase_frames": int((w > 0.5).sum()),
                     "head_clear_mm_max": float(1e3 * np.linalg.norm(clear0, axis=1).max())}
            return (clear0 if clear0.any() else None), diag0
        dh = dh + shift
        sg = float(cfg["head_offset_sigma_frames"])
        if sg > 0:  # the whole head-phase offset smoothed in time (its parts switch on frame by frame: the
            # head-relative target's weight, the clearance shift's direction), then cleared of the head again
            dh = gaussian_filter1d(dh, sg, axis=0, mode="nearest")
            res = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta + dh), ho + delta + dh, w > 0)
            if res.any():
                res = np.maximum(gaussian_filter1d(maximum_filter1d(res, 7, mode="nearest"), 2.0, mode="nearest"), res)
                u = (ho + delta + dh) - Hr
                u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
                dh = dh + res[:, None] * u
        push = np.linalg.norm(shift, axis=1)
        d_r = np.linalg.norm(ho + delta + dh - Hr, axis=1)
        d_0 = np.linalg.norm(ho + delta - Hr, axis=1)
        sel = w > 0.5
        diag = {"head_phase_frames": int(sel.sum()),
                "head_dist_mm_human_scaled_median": float(np.median(1e3 * s * dist[sel])) if sel.any() else None,
                "head_dist_mm_before_median": float(np.median(1e3 * d_0[sel])) if sel.any() else None,
                "head_dist_mm_after_median": float(np.median(1e3 * d_r[sel])) if sel.any() else None,
                "head_push_mm_max": float(1e3 * push.max()), "head_offset_mm_max": float(1e3 * np.linalg.norm(dh, axis=1).max())}
        return dh, diag

    def head_clear(self, clip: HOIInput, Tt: np.ndarray, Hr: np.ndarray, delta: np.ndarray, frames: np.ndarray
                   ) -> np.ndarray:
        """``[T, 3]`` the shift that clears the object (placed by ``delta``) of the robot head on ``frames``:
        per frame the smallest push over the head -> object direction and the torso's sideways (+-y),
        forward (x), up (z) and their diagonals; smoothed in time (``head_clear_sigma_frames``), then
        whatever the smoothing left inside is pushed out along head -> object. The radial push alone
        would lift a pair of glasses whose temple touches the side of the head over the crown, where a
        short sideways push clears it."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        T = len(Tt)
        sel = np.asarray(frames, bool)
        sel0 = sel.copy()
        shift = np.zeros((T, 3))
        if not sel.any():
            return shift
        P0 = moved(clip.part_poses(), delta)
        centre = clip.object_poses[:, :3, 3] + delta
        R = Tt[:, :3, :3]
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        dirs = [u, R[:, :, 1], -R[:, :, 1], R[:, :, 0], R[:, :, 2]]
        for a in (R[:, :, 0], R[:, :, 2]):
            for b in (R[:, :, 1], -R[:, :, 1]):
                v = a + b
                dirs.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        best = np.full(T, np.inf)
        # the gaps along every axis depend on the placement only, not on the push direction: computed once
        # for all directions (only the rates along each direction are per direction)
        tables = self._head_tables(clip, Tt, P0, sel)
        for i, d in enumerate(dirs):  # the first (radial) wins ties
            pd = self._push_along(tables, self._push_dirs(Hr + d, Hr), T, sel)
            better = pd < best - 1e-6
            best = np.where(better, pd, best)
            shift[better] = pd[better, None] * d[better]
            if i == 0:  # where the radial push is 0, no direction does better: the others on the rest only
                sel = sel & (pd > 0)
                if not sel.any():
                    break
        shift[~np.isfinite(best)] = 0.0
        if not shift.any():
            return shift
        shift = gaussian_filter1d(shift, float(self.config["head_clear_sigma_frames"]), axis=0, mode="nearest")
        res = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta + shift), centre + shift, sel0)
        if res.any():  # what the smoothing left inside, pushed out radially (smoothed, never below a frame's need)
            res = np.maximum(gaussian_filter1d(maximum_filter1d(res, 7, mode="nearest"), 2.0, mode="nearest"), res)
            u2 = centre + shift - Hr
            u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-9)
            shift = shift + res[:, None] * u2
        return shift

    def lift_weight(self, clip: HOIInput) -> np.ndarray:
        """``[T]`` 0 -> 1 as the human's object rises ``topo_lift_m`` above its support (table top over
        the plate, else the floor): 0 while it rests there."""
        low = lowest_vertices(clip.parts, clip.part_poses())
        if clip.table_poses is None or clip.table_vertices is None:
            # no table in the data (ARCTIC: the objects stand on a table that is not given): the support is the
            # lowest the object's lowest point comes in the clip, not the floor
            gap = low[:, 2] - float(low[:, 2].min())
        else:
            gap = low[:, 2] - support_heights(clip, SceneMap(), low[:, :2])
        lo_m, hi_m = self.config["topo_lift_m"]
        return np.clip((gap - lo_m) / (hi_m - lo_m), 0.0, 1.0)

    def head_turn(self, clip: HOIInput, q: np.ndarray, hw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """``[T, 4, 4]`` (human world) a rotation about the human's head joint that keeps the object's
        orientation relative to the head on head phases (``hw``, by ``head_turn``): the robot has no neck
        (G1; H2's head joints held at 0), so its head turns with the torso, ``q``'s torso rotation mapped
        back to the human's spine3 frame (the locomotion config's rotation offset) stands for the human's
        head. Without the turn, worn eyeglasses keep their world orientation while the robot head turns
        against the human's, and a temple runs into the side of the head."""
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.transform import Rotation

        Tt, _ = self.head_frames(q)
        off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
        Req = Tt[:, :3, :3] @ off.T
        b = clip.body
        Rh = b.rotations[:, b.index("head")]
        Rdev = np.einsum("tij,tkj->tik", Req, Rh)
        rv = Rotation.from_matrix(Rdev).as_rotvec() * (float(self.config["head_turn"]) * np.asarray(hw))[:, None]
        rv = gaussian_filter1d(rv, float(self.config["head_sigma_frames"]), axis=0, mode="nearest")
        Rd = Rotation.from_rotvec(rv).as_matrix()
        piv = b.positions[:, b.index("head")]
        E = np.tile(np.eye(4), (len(Rd), 1, 1))
        E[:, :3, :3] = Rd
        E[:, :3, 3] = piv - np.einsum("tij,tj->ti", Rd, piv)
        ang = np.degrees(np.linalg.norm(rv, axis=1))
        sel = np.asarray(hw) > 0.5
        self._turn_R = Rd  # head_offset turns the human's eyes with the object (the offset stays the human's, turned)
        return E, {"head_turn_deg_median": float(np.median(ang[sel])) if sel.any() else 0.0, "head_turn_deg_max": float(ang.max())}

    def _topo_program(self) -> tuple[Any, list[str]]:
        """The body keypoints' forward kinematics (``TOPO_LINKS``; the head: the head geom centre, as
        :meth:`head_frames`), compiled once."""
        key = ("topo_fk",)
        # a robot without a head geom (RP1: its head is part of the torso mesh) has no head point; the torso is
        # the body stage's torso link (G1 / H2: torso_link)
        pairs = [(h, r) for h, r in self.TOPO_LINKS if r != "head" or self._head is not None]
        humans = [h for h, _ in pairs]
        if key not in self.body._compiled:
            import jax.numpy as jnp

            links = [self.body.model.config.root_link if r is None else self._head["link"] if r == "head" else
                     self.body.torso_link if r == "torso_link" else r for _, r in pairs]
            js = jnp.asarray([self.body.model.link_joint_index(lk) for lk in links])
            robot = self.body.robot
            self.body._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[js], (np.zeros(robot.nq),))
        return self.body._compiled[key], humans

    def _topo_compile(self) -> float:
        """Compile :meth:`_topo_program` (if not yet); the seconds it took. ``retarget`` calls it before
        the timed stages (as :meth:`_head_program`), so that no compilation falls into the timed
        topology offset."""
        if ("topo_fk",) in self.body._compiled:
            return 0.0
        t0 = time.perf_counter()
        self._topo_program()
        return time.perf_counter() - t0

    def topology_offset(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray, q: np.ndarray, held: np.ndarray
                        ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """``[T, 3]`` the object offset (added to ``delta``) that keeps the object's place in the
        interaction mesh of the body without its hands (OmniRetarget's / TopoRetarget's Laplacian
        coordinates, here with the body fixed and the object's translation free). Per frame: a Delaunay
        mesh over the human's body keypoints (``TOPO_LINKS``), the table's top corners and
        ``topo_object_points`` object points; Laplacian ``L`` (weights ``exp(-k d)``). The robot's points:
        the body keypoints of ``q`` (a solve without palm targets), the table corners by the scene map,
        the object points placed by ``delta`` plus the unknown ``t``. ``L P_r - s L P_h`` is linear in
        ``t``: closed-form least squares, pulled toward 0 by ``topo_reg``. Weighted by ``held`` (0 where
        no hand is at the object: it stays where stage 1 put it, on its support), smoothed in time,
        capped at ``topo_max_m``."""
        from scipy.ndimage import gaussian_filter1d

        from extreme_motion_retargeting.tasks.dexterous import interaction_mesh as im_mod
        from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

        cfg = self.config
        T = clip.num_frames
        # only where the human's object is off its support: a resting object stays on the table
        w = np.clip(np.asarray(held, dtype=np.float64), 0.0, 1.0) * self.lift_weight(clip)
        if cfg["head_relation"] and self._head is not None:  # near the head the head placement decides alone (both
            # at once would pull the object two ways)
            b_ = clip.body
            hw = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - b_.positions[:, b_.index("head")], axis=1),
                                float(cfg["head_near_m"]), float(cfg["head_far_m"]))
            w = w * (1.0 - hw)
        if w.max() <= 0:
            return None, {"topology": "no held frames"}
        stride = max(int(cfg.get("topo_stride", 1)), 1)
        decimated = cfg.get("topo_mode", "full") == "decimated" and stride > 1 and T > 2
        if decimated:
            sub = np.arange(0, T, stride, dtype=np.int64)
            if sub[-1] != T - 1:
                sub = np.append(sub, T - 1)
            q_eval = q if len(q) == len(sub) else q[sub]
        else:
            sub = None
            q_eval = q
        prog, humans = self._topo_program()
        X = prog(q_eval)
        R_pts = X[:, :, :3, 3].copy()
        hi = humans.index("head") if "head" in humans else None
        if hi is not None:
            R_pts[:, hi] = np.einsum("tij,j->ti", X[:, hi, :3, :3], self._head["center"]) + X[:, hi, :3, 3]
        b = clip.body
        H_pts = b.positions[:, b.indices(humans)]
        keep = [i for i, h in enumerate(humans) if h != "head"]  # the head: the fitted points below, or none
        R_pts, H_pts = R_pts[:, keep], H_pts[:, keep]
        if cfg["topo_head"] and hi is not None:  # the standard head's points on both heads (head_fit.py)
            from extreme_motion_retargeting.tasks.hoi.head_fit import HEAD_POINTS, human_head_points

            Xh = X[:, hi]
            fp = np.stack([self._head["landmarks"][n] for n in HEAD_POINTS])
            R_pts = np.concatenate([R_pts, np.einsum("tij,pj->tpi", Xh[:, :3, :3], fp) + Xh[:, None, :3, 3]], 1)
            H_pts = np.concatenate([H_pts, human_head_points(b, HEAD_POINTS)], 1)
        if sub is not None:
            R_pts = _interp_frames(sub, R_pts, T)
        # object points: a farthest-point subset of every part's hull points, in the part's frame
        n_obj = int(cfg["topo_object_points"])
        per = max(4, n_obj // max(1, len(clip.parts)))
        loc = []
        for j, part in enumerate(clip.parts):
            hp = hull_points(part)
            loc.append((j, hp[farthest_points(hp, min(per, len(hp)))]))
        Pp = clip.part_poses()
        Oh = np.concatenate([np.einsum("tij,nj->tni", Pp[:, j, :3, :3], v) + Pp[:, j, None, :3, 3] for j, v in loc], 1)
        Or = Oh + delta[:, None]
        # the table's top corners (fixed points; the scene map carries them to the robot's table)
        if clip.table_poses is not None and clip.table_vertices is not None:
            tv = np.asarray(clip.table_vertices, dtype=np.float64)
            lo, hi_ = tv.min(0), tv.max(0)
            thin = int(np.argmin(hi_ - lo))
            ax = [k for k in range(3) if k != thin]
            cs = []
            for a0 in (lo[ax[0]], hi_[ax[0]]):
                for a1 in (lo[ax[1]], hi_[ax[1]]):
                    c = np.zeros(3)
                    c[ax[0]], c[ax[1]], c[thin] = a0, a1, hi_[thin]
                    cs.append(c)
            cs = np.asarray(cs)
            Tab = clip.table_poses
            Ch = np.einsum("tij,nj->tni", Tab[:, :3, :3], cs) + Tab[:, None, :3, 3]
            # the corner on the top face: the one of +-thin that is up
            Cr = scene.points(Ch)
        else:
            Ch = np.zeros((T, 0, 3))
            Cr = Ch
        s = scene.scale
        nb, nc, no = R_pts.shape[1], Ch.shape[1], Oh.shape[1]
        k = float(cfg["topo_decay_k"])
        reg = float(cfg["topo_reg"])
        t_off = np.zeros((T, 3))
        idx = np.flatnonzero(w > 0)
        if decimated:
            N = nb + nc + no
            Ph_all = np.concatenate([H_pts[idx], Ch[idx], Oh[idx]], axis=1)
            Pr_all = np.concatenate([R_pts[idx], Cr[idx], Or[idx]], axis=1)
            p = 0
            n_idx = len(idx)
            while p < n_idx:
                t0 = idx[p]
                p1 = min(p + stride, n_idx)
                while p1 > p + 1 and idx[p1 - 1] - t0 >= stride:
                    p1 -= 1
                Ph_g = Ph_all[p:p1]
                Pr_g = Pr_all[p:p1]
                indptr, j_e = im_mod.delaunay_neighbors(Ph_g[0])
                deg = np.diff(indptr)
                i_e = np.repeat(np.arange(N), deg)
                has = np.flatnonzero(deg > 0)
                w_e = np.exp(-k * np.linalg.norm(Ph_g[:, j_e] - Ph_g[:, i_e], axis=2))
                L = np.zeros((p1 - p, N, N))
                L[:, i_e, j_e] = w_e
                row = L.sum(axis=2, keepdims=True)
                L /= -np.where(row > 1e-6, row, 1.0)
                L[:, has, has] = 1.0
                a = L[:, :, nb + nc:].sum(axis=2)
                r = s * np.matmul(L, Ph_g) - np.matmul(L, Pr_g)
                num = np.einsum("bn,bnd->bd", a, r)
                den = np.einsum("bn,bn->b", a, a) + reg * no
                t_off[idx[p:p1]] = num / den[:, None]
                p = p1
        else:
            for t in idx:
                Ph = np.concatenate([H_pts[t], Ch[t], Oh[t]])
                L = im_mod.laplacian_topology(Ph, k)
                Pr0 = np.concatenate([R_pts[t], Cr[t], Or[t]])
                a = L[:, nb + nc:].sum(1)  # d(L Pr)/dt per row
                r = s * (L @ Ph) - L @ Pr0  # wanted change of L Pr
                num = a @ r
                t_off[t] = num / (a @ a + reg * no)
        t_off *= w[:, None]
        t_off = gaussian_filter1d(t_off, float(cfg["topo_sigma_frames"]), axis=0, mode="nearest")
        nrm = np.linalg.norm(t_off, axis=1, keepdims=True)
        t_off *= np.minimum(1.0, float(cfg["topo_max_m"]) / np.maximum(nrm, 1e-12))
        sel = w > 0.5
        return t_off, {"topology_offset_mm_median_held": float(np.median(1e3 * np.linalg.norm(t_off[sel], axis=1))) if sel.any() else 0.0,
                       "topology_offset_mm_max": float(1e3 * np.linalg.norm(t_off, axis=1).max()),
                       "topology_offset_mm_median_xyz_held": [float(x) for x in np.median(1e3 * t_off[sel], 0)] if sel.any() else None}

    def _head_program(self, T: int) -> float:
        """Compile the head link's forward kinematics for ``T`` frames (if not yet); the seconds it took.
        ``retarget`` calls it before the timed stages, so that no compilation falls into the timed target
        building."""
        key = ("head_fk",)  # T: unused, the program works on blocks of frames
        if self._head is None or key in self.body._compiled:
            return 0.0
        t0 = time.perf_counter()
        j = self.body.model.link_joint_index(self._head["link"])
        robot = self.body.robot
        self.body._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[j], (np.zeros(robot.nq),))
        return time.perf_counter() - t0

    def head_frames(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Torso poses ``[T, 4, 4]`` and robot head points ``[T, 3]`` (the head geom centre) of ``q``."""
        self._head_program(len(q))
        Tt = self.body._compiled[("head_fk",)](q)
        return Tt, np.einsum("tij,j->ti", Tt[:, :3, :3], self._head["center"]) + Tt[:, :3, 3]

    def head_repush(self, clip: HOIInput, delta: np.ndarray, q: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """``[T, 3]`` the extra object offset that restores the head clearance on the body solution
        ``q`` (the body leans toward the object it brings to the head, so the head moves after the
        object was placed against the head of the previous solve)."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        Tt, Hr = self.head_frames(q)
        centre = clip.object_poses[:, :3, 3] + delta
        push = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta), centre, frames)
        if push.any():
            push = np.maximum(gaussian_filter1d(maximum_filter1d(push, 7, mode="nearest"), 2.0, mode="nearest"), push)
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        return push[:, None] * u

    def head_push(self, clip: HOIInput, Tt: np.ndarray, Hr: np.ndarray, Pp: np.ndarray, centre: np.ndarray,
                  frames: np.ndarray) -> np.ndarray:
        """``[T]`` the smallest shift (m) of the object along head centre -> ``centre`` that keeps its
        parts' convex hulls (poses ``Pp [T, parts, 4, 4]``) ``head_clearance_m`` away from each convex
        piece of the head (``head_slabs``; torso poses ``Tt``), on ``frames``. The gap along a face normal
        of either hull is linear in the shift, two hulls are apart when one axis separates them: closed form
        per frame and pair, the largest shift over the pairs."""
        return self._push_along(self._head_tables(clip, Tt, Pp, frames), self._push_dirs(centre, Hr), len(Tt))

    @staticmethod
    def _push_dirs(centre: np.ndarray, Hr: np.ndarray) -> np.ndarray:
        """``[T, 3]`` the unit push directions head centre -> ``centre``."""
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        return u

    def _push_along(self, tables: list[tuple], u: np.ndarray, T: int, frames: np.ndarray | None = None) -> np.ndarray:
        """``[T]`` :meth:`head_push` along the unit directions ``u [T, 3]`` from the gap tables of
        :meth:`_head_tables`, on ``frames`` (a subset of the tables' frames; None: all of them)."""
        clear = float(self.config["head_clearance_m"])
        push = np.zeros(T)
        for idx, a, Nw, R, op in tables:
            uu = u[idx]
            b1 = np.einsum("tpi,ti->tp", Nw, uu)
            b2 = -np.einsum("pi,tji,tj->tp", op[:, :3], R, uu)
            b = np.concatenate([b1, b2], 1)
            need = np.where(a >= clear, 0.0, np.where(b > 1e-9, (clear - a) / np.maximum(b, 1e-9), np.inf))
            p = np.minimum(need.min(1), 0.25)
            if frames is not None:  # frames outside the subset keep 0, as head_push on that subset
                keep = np.asarray(frames, bool)[idx]
                idx, p = idx[keep], p[keep]
            push[idx] = np.maximum(push[idx], p)
        return push

    def _head_tables(self, clip: HOIInput, Tt: np.ndarray, Pp: np.ndarray, frames: np.ndarray) -> list[tuple]:
        """The part of :meth:`head_push` that does not depend on the push direction: per pair of a head
        piece and an object hull whose bounding spheres are within the clearance, in chunks of frames,
        ``(frames, gaps [t, axes], head face normals (world) [t, planes, 3], object rotations [t, 3, 3],
        object hull planes)``; the gap along every separating axis is linear in the push, with the rate
        ``n . u`` (head normals) or ``-m . (R^T u)`` (object normals)."""
        clear = float(self.config["head_clearance_m"])
        idx = np.flatnonzero(frames)
        tables: list[tuple] = []
        if not len(idx):
            return tables
        hulls = []  # (part index, hull vertices, hull planes) in the part's frame
        n_keep = int(self.config["head_hull_points"])
        for j, part in enumerate(clip.parts):
            key = n_keep
            cached = part.__dict__.get("_head_hull")
            if cached is not None and cached[0] == key:  # the head offset and each re-push use the same hulls
                hulls += [(j, *h) for h in cached[1]]
                continue
            pieces = [_head_piece_hull(v, n_keep) for v in self._head_object_pieces(clip, part)]
            part.__dict__["_head_hull"] = (key, pieces)
            hulls += [(j, *h) for h in pieces]
        if not hulls:
            return tables
        pieces = self._head.get("pieces") or [(self._head["points"], self._head["planes"])]  # (one hull: a bare head)
        hc_mat = np.stack([hx.mean(0) for hx, _ in pieces])
        hr_vec = np.array([float(np.linalg.norm(hx - hc, axis=1).max()) for (hx, _), hc in zip(pieces, hc_mat, strict=True)])
        oc_mat = np.stack([ov.mean(0) for _, ov, _ in hulls])
        orad_vec = np.array([float(np.linalg.norm(ov - oc, axis=1).max()) for (_, ov, _), oc in zip(hulls, oc_mat, strict=True)])
        j_arr = np.array([j for j, _, _ in hulls], dtype=np.int64)
        Tt_idx = Tt[idx]
        Hc_all = np.einsum("tij,sj->tsi", Tt_idx[:, :3, :3], hc_mat) + Tt_idx[:, None, :3, 3]
        Pp_idx = Pp[idx][:, j_arr]
        Oc_all = np.einsum("thij,hj->thi", Pp_idx[:, :, :3, :3], oc_mat) + Pp_idx[:, :, :3, 3]
        d_all = Oc_all[:, None] - Hc_all[:, :, None]
        near_all = np.linalg.norm(d_all, axis=-1) < (hr_vec[:, None] + orad_vec[None, :] + clear)
        for s_i, h_i in zip(*np.nonzero(near_all.any(axis=0)), strict=True):
            hx, hp = pieces[s_i]
            j, ov, op = hulls[h_i]
            near = near_all[:, s_i, h_i]
            act = idx[near]
            act = act[~self._separated(ov, op, Tt, Pp, j, act, hp, hx, d_all[near, s_i, h_i], clear)]
            for c0 in range(0, len(act), 32):  # frame chunks: the vertex x plane tables stay small
                tables.append(self._head_gap_chunk(j, ov, op, Tt, Pp, act[c0:c0 + 32], hp, hx))
        return tables

    def _head_object_pieces(self, clip: HOIInput, part: Any) -> list[np.ndarray]:
        """:func:`object_pieces` with this method's object parts (``object_parts`` / ``object_parts_arctic``)."""
        meta = getattr(clip, "meta", None) or {}
        return object_pieces(clip, part, self.config[parts_setting(meta.get("dataset"), len(clip.parts) > 1)])

    @staticmethod
    def _separated(ov, op, Tt, Pp, j, idx, hp, hx, d, clear) -> np.ndarray:
        """``[t]`` frames where one face normal of the pair already keeps the object hull and the head piece
        ``clear`` apart: the head face most aligned with head -> object (``d``, world) and the object face
        most aligned with object -> head. :meth:`head_push` takes the smallest push over every face normal
        of both hulls, and 0 when one of them separates, so these frames need no push. A margin of 1 nm
        covers the round-off between this test and the full table (the same gap, other operations).
        Any face that separates proves it, so the face choice and the gaps here are computed in the
        cheapest order: the normals carried into the other hull's frame, then one ``[t, 3] x [3, N]``
        matrix product per hull (vertices in their own frame), not the posed vertices."""
        Rt, pt = Tt[idx, :3, :3], Tt[idx, :3, 3]
        R, p = Pp[idx, j, :3, :3], Pp[idx, j, :3, 3]
        k = np.argmax(np.einsum("tji,tj->ti", Rt, d) @ hp[:, :3].T, axis=1)  # head face toward the object
        nk = np.einsum("tij,tj->ti", Rt, hp[k, :3])  # its normal, world
        # n.(R v + p) + e - n.pt over the object vertices v (object frame)
        g1 = (np.einsum("tji,tj->ti", R, nk) @ ov.T).min(1) + np.einsum("ti,ti->t", nk, p - pt) + hp[k, 3]
        m = np.argmax(np.einsum("tji,tj->ti", R, -d) @ op[:, :3].T, axis=1)  # object face toward the head
        mw = np.einsum("tij,tj->ti", R, op[m, :3])  # its normal, world
        # m.(R^T (Rt h + pt - p)) + e over the head vertices h (torso frame)
        g2 = (np.einsum("tji,tj->ti", Rt, mw) @ hx.T).min(1) + np.einsum("ti,ti->t", mw, pt - p) + op[m, 3]
        return np.maximum(g1, g2) >= clear + 1e-9

    @staticmethod
    def _head_gap_chunk(j, ov, op, Tt, Pp, idx, hp, hx) -> tuple:
        Rt, pt = Tt[idx, :3, :3], Tt[idx, :3, 3]
        Hw = np.einsum("tij,nj->tni", Rt, hx) + pt[:, None]  # head hull vertices, world
        Nw = np.einsum("tij,pj->tpi", Rt, hp[:, :3])  # head face normals, world
        Dw = hp[None, :, 3] - np.einsum("tpi,ti->tp", Nw, pt)
        R, p = Pp[idx, j, :3, :3], Pp[idx, j, :3, 3]
        Ow = np.einsum("tij,nj->tni", R, ov) + p[:, None]
        # head normals: gap = min over object vertices of n.x + d, rate n.u (the normal x vertex tables
        # as matrix products: BLAS, where einsum loops)
        a1 = np.matmul(Nw, Ow.transpose(0, 2, 1)).min(2) + Dw
        # object normals (object frame): gap = min over head vertices of m.y + e, rate -m.(R^T u)
        Hl = np.einsum("tji,tnj->tni", R, Hw - p[:, None])
        a2 = np.matmul(op[None, :, :3], Hl.transpose(0, 2, 1)).min(2) + op[None, :, 3]
        return idx, np.concatenate([a1, a2], 1), Nw, R, op


def robot_head(robot: str, torso: str, slabs: int) -> tuple[dict[str, Any] | None, Any]:
    """The robot head (the evaluator's head geom: the mesh ``evaluation.head_mesh`` of the robot config,
    G1: ``head_link`` on ``torso_link``; H2: ``head_yaw_link`` on its head joints): its centre and the
    planes of its convex hull in the frame of the ``torso`` link, for the head-phase object placement,
    and the compiled MuJoCo model of ``robot`` (None for the head when the robot has no head mesh).
    Joints between the torso and the head (H2: ``head_pitch_joint``, ``head_yaw_joint``; G1: none)
    are held at 0 (``fixed_joints``): the head is rigid on the torso, as the G1 head, and the body
    locomotion config does not track them either. ``pieces``: the head cut into ``slabs`` convex slabs."""
    import mujoco
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    mj = MjRobotModel(robot)
    m = mj.model
    head_mesh = mj.config.evaluation.get("head_mesh", "head_link")  # as eval.hoi.build_context
    geoms = [g for g in mj.eval_geoms + mj.visual_geoms if m.geom_dataid[g] >= 0
             and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == head_mesh]
    if not geoms:
        return None, mj
    g = geoms[0]
    mid = m.geom_dataid[g]
    v = np.asarray(m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], dtype=np.float64)
    R = Rotation.from_quat(np.asarray(m.geom_quat[g]), scalar_first=True).as_matrix()
    pos = np.asarray(m.geom_pos[g], dtype=np.float64)
    body, tb = int(m.geom_bodyid[g]), m.body(torso).id
    fixed: list[str] = []
    if body != tb:  # the head on joints of its own: the geom in the torso frame at the zero pose
        b = body
        while b != tb:
            if b == 0:
                raise ValueError(f"{robot}: the head mesh {head_mesh!r} is not on {torso}")
            fixed += [m.joint(int(j)).name for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
            b = int(m.body_parentid[b])
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        Rt = d.xmat[tb].reshape(3, 3)
        R = Rt.T @ d.geom_xmat[g].reshape(3, 3)
        pos = Rt.T @ (d.geom_xpos[g] - d.xpos[tb])
    pts = v @ R.T + pos
    hull = ConvexHull(pts)
    faces = np.asarray(m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]])
    # the standard skeleton's head points on this robot's head, labelled in its config (tasks/hoi/head_fit.py);
    # the eye point is the eyes' midpoint
    from extreme_motion_retargeting.tasks.hoi.head_fit import fit_head_points, robot_head_landmarks

    fit = fit_head_points(pts)
    labels = robot_head_landmarks(robot)  # the robot config's labelled head points win
    if labels:
        fit.update({k: v for k, v in labels.items() if k in fit})
    eye = 0.5 * (fit["left_eye"] + fit["right_eye"])
    return {"link": torso, "mesh": head_mesh, "center": pos, "planes": hull.equations, "points": pts[hull.vertices],
            "eye": eye, "fit": fit, "landmarks": fit, "pieces": head_slabs(pts, faces, int(slabs)),
            "fixed_joints": tuple(reversed(fixed))}, mj


def head_slabs(pts: np.ndarray, faces: np.ndarray, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The head mesh (``pts`` in the torso frame, triangles ``faces``) cut into ``n`` slabs of equal height
    across the torso's z axis, each slab's convex hull as ``(vertices, planes)``. A slab of the solid
    lies in the hull of its surface between the two cuts (cut lines included), so the hulls together
    cover the head; each is narrower than the one hull where the head is."""
    import trimesh
    from scipy.spatial import ConvexHull

    if n <= 1:
        h = ConvexHull(pts)
        return [(pts[h.vertices], h.equations)]
    mesh = trimesh.Trimesh(pts, faces, process=False)
    z = np.linspace(pts[:, 2].min(), pts[:, 2].max(), n + 1)
    out = []
    for z0, z1 in zip(z[:-1], z[1:], strict=True):
        sl = trimesh.intersections.slice_mesh_plane(mesh, (0.0, 0.0, 1.0), (0.0, 0.0, z0))
        sl = trimesh.intersections.slice_mesh_plane(sl, (0.0, 0.0, -1.0), (0.0, 0.0, z1))
        v = np.asarray(sl.vertices, dtype=np.float64)
        if len(v) < 4 or np.ptp(v, axis=0).min() < 1e-6:
            continue
        h = ConvexHull(v)
        out.append((v[h.vertices], h.equations))
    return out


def reduce_head_pieces(head: dict[str, Any], n: int) -> dict[str, Any]:
    """``head`` with each of its ``pieces`` on a farthest-point subset of ``n`` of its vertices, as the
    object parts' hulls."""
    from scipy.spatial import ConvexHull

    from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

    pieces = []
    for pts, planes in head["pieces"]:
        if len(pts) > int(n):
            pts = np.asarray(pts, dtype=np.float64)
            pts = pts[farthest_points(pts, int(n))]
            hull = ConvexHull(pts)
            pts, planes = pts[hull.vertices], hull.equations
        pieces.append((pts, planes))
    return {**head, "pieces": pieces}


def object_pieces(clip: HOIInput, part: Any, parts_dir: Any) -> list[np.ndarray]:
    """Vertex sets (the part's frame) whose convex hulls stand for an object part in the head barrier:
    its convex decomposition (``parts_dir``, the floating hands' parts) when the object has no open
    cavity, else the part's own vertices (one hull). One hull of the eyeglasses spans the gap between the
    temples, so a head between them is inside it; an open cup keeps its one hull, because the evaluator
    fills the cavity and counts head points in it."""
    v = np.asarray(part.vertices, dtype=np.float64)
    meta = getattr(clip, "meta", None) or {}
    if meta.get("object_open_cavity", False):
        return [v]
    from extreme_motion_retargeting.tasks.dexterous.object_parts import load_object_parts

    obj = meta.get("object")
    if parts_dir is None or obj is None:
        return [v]
    name = f"{obj}/{part.name}" if len(clip.parts) > 1 else obj
    try:
        pieces = [np.asarray(x, dtype=np.float64) for x in load_object_parts(parts_dir, name)]
    except FileNotFoundError:
        return [v]
    pieces = [x for x in pieces if len(x) >= 4 and np.ptp(x, axis=0).min() > 1e-6]
    return pieces or [v]


__all__ = ["TOPO_LINKS", "HeadAvoidanceMixin", "head_slabs", "object_pieces", "reduce_head_pieces", "robot_head"]
