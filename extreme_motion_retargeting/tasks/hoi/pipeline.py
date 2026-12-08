"""Whole-body HOI retargeting cascade (:class:`HOIPipeline`).

Contact is decided first, in the object frame, by the dexterous floating-hand solver; the whole
humanoid body then follows the solved palms:

1. **Scene and object** (:mod:`~extreme_motion_retargeting.tasks.hoi.object_stage`): uniform leg scale
   ``s = robot_leg / human_leg``, floor drop from rest ankle height, real-size object mapped so its
   lowest point stays on its support; held objects optionally refined by the body-object interaction
   mesh and head-phase placement (:mod:`~extreme_motion_retargeting.tasks.hoi.head_avoidance`).
2. **Floating hands** (:mod:`~extreme_motion_retargeting.tasks.hoi.floating`): one dexterous solve
   per hand against the real-size object, the left hand in its mirrored scene.
3. **Whole body** (:mod:`~extreme_motion_retargeting.tasks.hoi.body_stage`): per-frame differential-IK
   passes with link-pair self-collision, whole-trajectory banded Gauss-Newton smoothing and Pass-3
   CBF tracking (:class:`BodyStage`).
4. **Feedback** (:meth:`HOIPipeline.feedback` and :func:`rest_hold`): rigid lifted objects optionally
   follow achieved palm residuals while resting frames stay still.

Registered as ``"hand_first"`` (:data:`extreme_motion_retargeting.tasks.hoi.METHODS`); :class:`HOIFastPipeline`,
registered as ``"hand_first_fast"``, is the same cascade with the settings of :meth:`HOIConfig.fast`.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers
from extreme_motion_retargeting.solvers.block_programs import RowProgram, map_count, map_limit
from extreme_motion_retargeting.tasks.hoi import head_still
from extreme_motion_retargeting.tasks.hoi.body_stage import BodyStage
from extreme_motion_retargeting.tasks.hoi.config import (
    DEFAULTS,
    HOIConfig,
    load_body_config,
    torso_link,
)
from extreme_motion_retargeting.tasks.hoi.elbow_rows import smooth_frames as elbow_smooth_frames
from extreme_motion_retargeting.tasks.hoi.floating import PARTS_SETTINGS, parts_setting
from extreme_motion_retargeting.tasks.hoi.head_avoidance import HeadAvoidanceMixin, _interp_frames
from extreme_motion_retargeting.tasks.hoi.leg_rows import smooth_frames as leg_smooth_frames
from extreme_motion_retargeting.tasks.hoi.object_stage import (
    blend_rotations,
    contact_blend,
    distance_blend,
    hand_object_distance,
    human_leg,
    lowest_vertices,
    moved,
    place_object,
    rest_hold,
    rotated_clip,
    smooth_off_contact,
    smooth_poses,
    support_heights,
    support_lift,
)
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap, mirror_pose, palm_from_floating
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput, HOIResult


class HOIPipeline(HeadAvoidanceMixin):
    """Whole-body HOI retargeting cascade. ``config`` overrides :class:`HOIConfig` / :data:`DEFAULTS`."""

    name = "hand_first"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | HOIConfig | None = None) -> None:
        self.robot = robot
        overrides = config.to_dict() if isinstance(config, HOIConfig) else config
        self.settings = HOIConfig.from_dict(overrides, robot=robot)
        # Plain ordered dict view, read by the stage helpers and stored as meta["settings"]
        self.config: dict[str, Any] = self.settings.to_dict()
        self._ready = False

    # ------------------------------------------------------------------ set-up (not timed)
    def _setup(self) -> None:
        if self._ready:
            return
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
        from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver
        from extreme_motion_retargeting.tasks.locomotion.engine import chain_length

        cfg = self.config
        self.robot_cfg = HumanoidConfig.load(self.robot)
        self._head_model(torso_link(load_body_config(cfg["body_config"])))
        self._reduce_head_hull()
        self.body = BodyStage(self.robot, cfg, head_centre=None if self._head is None else self._head["center"],
                              fixed_joints=() if self._head is None else self._head["fixed_joints"])
        self.hoi_cfg = self.body.hoi_cfg
        # stage 2: the base's shared floating-hand solve (tasks/hoi/floating.py)
        self._floating = FloatingHandSolver(cfg["hand"], object_parts=cfg["object_parts"],
                                            object_parts_arctic=cfg["object_parts_arctic"],
                                            object_parts_humoto=cfg["object_parts_humoto"],
                                            max_planes=int(cfg["object_max_planes"]),
                                            delta_max_mm_with_parts=float(cfg["delta_max_mm_with_parts"]),
                                            release=False, robot=self.robot)
        self._floating.mj_model = self._mj  # the head model's compiled MuJoCo model, for the overlap check
        self._hand = self._floating.hand
        self._last_floating: dict[str, Any] = {}
        tfs0 = self.body.model.zero_pose_transforms()
        # the locomotion config's leg chains (G1 / H2: hip_pitch -> knee -> ankle_roll link origins)
        self.robot_leg = float(np.mean([chain_length([self.body.model.link_position(p, tfs0) for p in chain])
                                        for chain in self.body.loco.config.scaling.leg.robot]))
        self._ready = True

    def scene_map(self, clip: HOIInput) -> tuple[SceneMap, Any]:
        """The scene map (``s`` = robot leg / human leg, floor drop from the rest ankle height) and the
        locomotion clip parameters with that uniform scale."""
        from extreme_motion_retargeting.tasks.locomotion.engine import ClipParams

        body = clip.body
        loco = self.body.loco
        s = self.robot_leg / human_leg(body)
        ankle = float(np.mean([body.rest_height(a) for a in loco.config.floor.human_ankles]))
        dz = s * (ankle + body.floor_z) - self.body.model.config.ankle_height
        return SceneMap(s, (0.0, 0.0, -dz)), ClipParams(s, s, dz, None, None, ankle)

    # ------------------------------------------------------------------ stage 2 & stage 4 helpers
    def floating_hands(self, clip: HOIInput) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, Any]]:
        """Stage 2: floating-hand solutions ``[T, 6 + n]`` per side (in that hand's scene) and timing,
        from :class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver`."""
        q: dict[str, np.ndarray] = {}
        timing: dict[str, float] = {}
        diag: dict[str, Any] = {}
        self._last_floating = {}
        pair = self._floating.solve_pair(clip, self.config["preset"], couple="auto")
        for side in SIDES:
            fh = pair[side]
            self._last_floating[side] = fh
            for key in ("hand_hand_max_mm", "hand_hand_max_mm_independent"):
                if key in fh.diagnostics:
                    diag[f"{side}_{key}"] = fh.diagnostics[key]
            q[side] = np.asarray(fh.q, dtype=np.float64)
            timing[f"{side}_hand_solve_s"] = float(fh.solve_s)
            timing[f"{side}_hand_compile_s"] = float(fh.timing.get("compile_s", 0.0))
            diag[f"{side}_hand_feasible_frames"] = fh.diagnostics.get("feasible_frames")
        return q, timing, diag

    def palm_world(self, q_float: np.ndarray, side: str) -> np.ndarray:
        """``[T, 4, 4]`` floating palm poses in the human's world (the left one mirrored back)."""
        T = palm_from_floating(q_float)
        return mirror_pose(T, self.hoi_cfg.hand_mirror) if side == "left" else T

    def feedback(self, clip: HOIInput, q: np.ndarray, achieved: np.ndarray, near: np.ndarray, blend: np.ndarray,
                 obj_delta: np.ndarray, scene: SceneMap, other: np.ndarray | None = None
                 ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Stage 4: where the body did not reach a palm target, either move the object with the palm
        (``feedback = "shift"``) or keep everything (``"none"``)."""
        from scipy.spatial.transform import Rotation

        mode = self.config["feedback"]
        if mode == "none" or clip.articulated or len(clip.parts) != 1:
            return None, {}
        if mode != "shift":
            raise ValueError(f"hand_first feedback {mode!r}: 'shift' or 'none'")
        low = lowest_vertices(clip.parts, moved(clip.part_poses(), obj_delta))
        height = low[:, 2] - support_heights(clip, scene, low[:, :2])
        held = np.clip((height - 0.005) / 0.01, 0.0, 1.0)
        w = blend * held[:, None]  # [T, 2]
        dom = np.argmax(w, axis=1)
        idx = np.arange(len(w))
        wo = w if other is None else other * held[:, None]
        r = np.clip(w[idx, dom] - wo[idx, 1 - dom], 0.0, 1.0)
        trans = (achieved[idx, dom, :3, 3] - near[idx, dom, :3, 3]) * r[:, None]
        Rd = np.einsum("tij,tkj->tik", achieved[idx, dom, :3, :3], near[idx, dom, :3, :3])
        Rs = Rotation.from_rotvec(Rotation.from_matrix(Rd).as_rotvec() * r[:, None]).as_matrix()
        pivot = near[idx, dom, :3, 3]
        E = np.tile(np.eye(4), (len(w), 1, 1))
        E[:, :3, :3] = Rs
        E[:, :3, 3] = pivot + trans - np.einsum("tij,tj->ti", Rs, pivot)  # rotate about the palm, then move
        shift = np.linalg.norm(trans, axis=1) * 1e3
        return E, {"feedback_shift_mm_max": float(shift.max()), "feedback_shift_mm_median_held": (
            float(np.median(shift[held > 0])) if (held > 0).any() else 0.0), "feedback_held_frames": int((held > 0).sum())}

    # ------------------------------------------------------------------ free fingers (finger_mode)
    def object_pieces(self, clip: HOIInput) -> tuple[np.ndarray, np.ndarray]:
        """The object's plane-reduced convex pieces for the hand-object barrier: planes ``[Pc, H, 4]`` in
        their part's frame (outside: ``n . x + b > 0``) and each piece's part index ``[Pc]``."""
        from extreme_motion_retargeting.tasks.dexterous.object_parts import load_object_parts, reduced_parts

        H = int(self.config["object_max_planes"])
        meta = getattr(clip, "meta", None) or {}
        d = self.config[parts_setting(meta.get("dataset"), len(clip.parts) > 1)]
        eqs, owner = [], []
        for p, part in enumerate(clip.parts):
            pieces = None
            if d is not None and meta.get("object") is not None:
                name = f"{meta['object']}/{part.name}" if len(clip.parts) > 1 else meta["object"]
                try:
                    pieces = [np.asarray(x, dtype=np.float64) for x in load_object_parts(d, name)]
                except FileNotFoundError:
                    pieces = None
            if not pieces:
                pieces = [np.asarray(part.vertices, dtype=np.float64)]
            if meta.get("object_open_cavity", False) and len(clip.parts) == 1 and clip.dexterous.get("right") is not None:
                from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject
                from extreme_motion_retargeting.tasks.dexterous.pipeline import cavity_plug

                self._floating._setup()
                dex = clip.dexterous["right"]
                obj = ConvexPartsObject(pieces, dex.episode.object_poses, max_planes=H)
                pl = cavity_plug(dex, obj, float(self._floating._pipe.settings("surface").cavity_plug_mm))
                if pl is not None and pl[0] is not None:
                    pieces = [np.asarray(x, dtype=np.float64) for x in pl[0].parts]
            red, _ = reduced_parts(pieces, H)
            for e, _v, _err in red:
                row = np.zeros((H, 4))
                row[:, 3] = -1e3  # unused planes: never the largest value of their piece
                row[: len(e)] = e
                eqs.append(row)
                owner.append(p)
        n = 1 << int(np.ceil(np.log2(max(len(eqs), 1))))
        pad = np.zeros((H, 4))
        pad[:, 3] = 1e3  # a padding piece: every point 1 km outside it
        eqs += [pad] * (n - len(eqs))
        owner += [0] * (n - len(owner))
        return np.stack(eqs), np.asarray(owner, dtype=np.int64)

    @staticmethod
    def world_planes(eq: np.ndarray, owner: np.ndarray, part_poses: np.ndarray) -> np.ndarray:
        """``[T, Pc, H, 4]`` world planes of the pieces ``eq [Pc, H, 4]`` (part frames) at part poses
        ``[T, P, 4, 4]``; padding planes and pieces stay as they are."""
        Pw = part_poses[:, owner]  # [T, Pc, 4, 4]
        R, o = Pw[..., :3, :3], Pw[..., :3, 3]
        n = np.einsum("tpij,phj->tphi", R, eq[..., :3])
        b = eq[None, ..., 3] - np.einsum("tphi,tpi->tph", n, o)
        inert = np.abs(eq[..., 3]) >= 1e3 - 1e-9
        b = np.where(inert[None], eq[None, ..., 3], b)
        return np.ascontiguousarray(np.concatenate([n, b[..., None]], -1))

    def pad_setup(self, clip: HOIInput, P_all: list[np.ndarray], fingers: np.ndarray, cblend: np.ndarray,
                  blend: np.ndarray) -> dict[str, Any]:
        """The pad points of ``finger_mode`` "joint" / "track": per hand, the ``joint_pads`` hand spheres that
        are most often within ``joint_pad_near_mm`` of the object in the floating solution on contact frames."""
        import jax.numpy as jnp
        from scipy.ndimage import gaussian_filter1d

        cfg, body = self.config, self.body
        T = clip.num_frames
        N = int(cfg["joint_pads"])
        key = ("padfk",)
        compile_s = 0.0
        if key not in body._compiled:
            tc = time.perf_counter()
            wrist = np.array([body.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))
            idx = jnp.asarray(np.concatenate([body.hand_spheres[s] for s in SIDES]))
            robot = body.robot

            def fk(x):
                tfs = robot.joint_to_world_transforms(x)
                return tfs[wrist] @ mounts, robot._link_collision_positions(tfs)[idx]

            body._compiled[key] = RowProgram(fk, (np.zeros(robot.nq),))
            compile_s = time.perf_counter() - tc
        q = np.tile(np.asarray(body.robot.default_configuration, dtype=np.float64), (T, 1))
        q[:, body.finger_q] = fingers
        palms, pos = body._compiled[key](q)
        palms, pos = np.asarray(palms), np.asarray(pos)
        n_r = len(body.hand_spheres["right"])
        side = np.r_[np.zeros(n_r, int), np.ones(len(pos[0]) - n_r, int)]
        inv = np.linalg.inv(palms)  # [T, 2, 4, 4]
        inv_s = inv[:, side]  # [T, n, 4, 4]
        lip = np.einsum("tsij,tsj->tsi", inv_s[..., :3, :3], pos) + inv_s[..., :3, 3]  # in the palm frame
        tp = time.perf_counter()
        eq, owner = self.object_pieces(clip)  # per object preprocessing, as the floating hands' convex parts
        prep_s = time.perf_counter() - tp
        Wh = self.world_planes(eq, owner, clip.part_poses())  # the human's object (the floating hands' world)
        radii = np.asarray(body.robot.flat_collision_radii, dtype=np.float64)
        flat = np.concatenate([body.hand_spheres[s] for s in SIDES])
        near, far = 1e-3 * float(cfg["joint_pad_near_mm"]), 1e-3 * float(cfg["joint_pad_far_mm"])
        sel, wts, lips = [], [], []
        for k in range(2):
            ids = np.flatnonzero(side == k)
            X = np.einsum("tij,tnj->tni", P_all[k][:, :3, :3], lip[:, ids]) + P_all[k][:, None, :3, 3]
            gap = np.empty(X.shape[:2])
            for a in range(0, T, 32):  # blocks of frames: [t, n, Pc, H] is large for a whole clip
                val = np.einsum("tnk,tphk->tnph", X[a:a + 32], Wh[a:a + 32, ..., :3]) + Wh[a:a + 32, None, ..., 3]
                gap[a:a + 32] = val.max(-1).min(-1)
            gap -= radii[flat[ids]][None]  # [T, n]
            on = cblend[:, k] > 0
            score = ((gap < near) & on[:, None]).sum(0) + 1e-6 * (-np.median(np.where(on[:, None], gap, far), 0))
            top = ids[np.argsort(-score)[:N]]
            sel.append(top)
            g = gap[:, np.searchsorted(ids, top)]
            w = np.clip((far - g) / (far - near), 0.0, 1.0) * blend[:, k, None]
            sg = float(cfg["joint_pad_sigma_frames"])
            if sg > 0:
                w = gaussian_filter1d(w, sg, axis=0, mode="nearest")
            wts.append(w)
            lips.append(lip[:, top])
        sel = np.concatenate(sel)
        frame, local = body.sphere_layout(flat[sel])
        return {"frame": frame, "local": local, "lip": np.concatenate(lips, 1), "w": np.concatenate(wts, 1),
                "eq": eq, "owner": owner, "compile_s": compile_s, "prep_s": prep_s, "spheres": flat[sel]}

    def set_pads(self, frames: dict[str, np.ndarray], pads: dict[str, Any], near_all: np.ndarray,
                 part_poses: np.ndarray, E: np.ndarray | None = None, hold: np.ndarray | None = None,
                 weight: bool = True) -> None:
        """The pad and barrier rows' frame data (in place on ``frames``)."""
        T = len(near_all)
        N = pads["lip"].shape[1] // 2
        side = np.r_[np.zeros(N, int), np.ones(N, int)]
        ns = near_all[:, side]  # [T, 2N, 4, 4]
        tgt = np.einsum("tnij,tnj->tni", ns[..., :3, :3], pads["lip"]) + ns[..., :3, 3]
        if E is not None:
            tgt = np.einsum("tij,tnj->tni", E[:, :3, :3], tgt) + E[:, None, :3, 3]
        if hold is not None:
            tgt = tgt + hold[:, None]
        frames["pad_target"] = np.ascontiguousarray(tgt)
        frames["pad_frame"] = np.ascontiguousarray(np.tile(pads["frame"], (T, 1)))
        frames["pad_local"] = np.ascontiguousarray(np.tile(pads["local"], (T, 1, 1)))
        if weight:
            frames["pad_w"] = np.ascontiguousarray(pads["w"])
        frames["obj_planes"] = self.world_planes(pads["eq"], pads["owner"], part_poses)

    def _stage4(self, clip: HOIInput, clip_in: HOIInput, q: np.ndarray, near_all: np.ndarray, blend: np.ndarray,
                cblend: np.ndarray, delta: np.ndarray, scene: SceneMap,
                achieved: np.ndarray | None = None) -> dict[str, Any]:
        """Stage 4 on the trajectory ``q``: feedback transform ``E``, rest hold and final object poses."""
        cfg = self.config
        if achieved is None:
            achieved = self.body.palm_poses(q)
        t4 = time.perf_counter()
        E, d4 = self.feedback(clip, q, achieved, near_all, blend, delta, scene, other=cblend)
        feedback_s = time.perf_counter() - t4
        diag = dict(d4)
        obj_poses = moved(clip.object_poses, delta)
        part_poses = moved(clip.part_poses(), delta)
        stage1_parts = part_poses
        if E is not None:
            obj_poses = E @ obj_poses
            part_poses = E[:, None] @ part_poses
        # where the human's object rests, the robot's stays put (the evaluator's rest rule)
        hold, dh_ = rest_hold(clip_in, obj_poses, float(cfg["rest_speed_mps"]), int(cfg["rest_ramp_frames"]),
                              str(cfg["rest_ramp"]))
        if hold is not None:
            obj_poses[:, :3, 3] += hold
            part_poses[:, :, :3, 3] += hold[:, None]
            diag.update(dh_)
        return {"E": E, "hold": hold, "obj_poses": obj_poses, "part_poses": part_poses, "stage1_parts": stage1_parts,
                "diag": diag, "feedback_s": feedback_s}

    # ------------------------------------------------------------------ retarget stages
    def _build_stage3_targets(self, clip: HOIInput, scene: SceneMap, params: Any, delta: np.ndarray,
                              floating: dict[str, np.ndarray]) -> dict[str, Any]:
        """Stage 3 target assembly: finger arrays, blended palm targets, arm directions, smoothing frames and pads."""
        cfg = self.config
        t3 = time.perf_counter()
        T = clip.num_frames
        names = list(self.body.joint_names)
        hand_names = list(self._hand.joint_names)
        order = sorted(self.body.finger_joints["right"] + self.body.finger_joints["left"])
        fingers = np.zeros((T, len(order)))  # both hands' finger joints, robot q order
        palm = np.zeros((T, 2, 4, 4))
        palm_w = np.zeros((T, 2))
        blend = np.zeros((T, 2))
        cblend = np.zeros((T, 2))  # contact ramps only (no near-distance term): the hands that hold
        near_all = np.zeros((T, 2, 4, 4))
        P_all, palm_free = [], []
        for k, side in enumerate(SIDES):
            for j, n in enumerate(hand_names):
                fingers[:, order.index(names.index(self.hoi_cfg.hand_name(n, side)))] = floating[side][:, 6 + j]
            # coupled joints (RP Hand): each source within the hand's coupled range (the floating solve can step
            # past it by a few mrad, where the law leaves the follower's URDF range), the follower on its law of
            # that source, so the joint-limit clip below moves neither
            followers = hand_followers(self._hand)
            if followers:
                lo_h, hi_h = self._hand.q_lower.numpy(), self._hand.q_upper.numpy()
                for n, j, coef in followers:
                    src = np.clip(floating[side][:, 6 + j], lo_h[j], hi_h[j])
                    fingers[:, order.index(names.index(self.hoi_cfg.hand_name(hand_names[j], side)))] = src
                    fingers[:, order.index(names.index(self.hoi_cfg.hand_name(n, side)))] = follower_value(coef, src)
            P = self.palm_world(floating[side], side)
            P = smooth_off_contact(P, clip.contact_frames[side], int(cfg["contact_ramp"]),
                                   float(cfg["near_pos_sigma_frames"]), float(cfg["near_rot_sigma_frames"]))
            P_all.append(P)
            a = contact_blend(clip.contact_frames[side], int(cfg["contact_ramp"]))
            cblend[:, k] = a
            a = np.maximum(a, distance_blend(hand_object_distance(clip, side, a < 1.0, float(cfg["far_m"])),
                                             float(cfg["near_m"]), float(cfg["far_m"])))
            blend[:, k] = a
            near = moved(P, delta)  # object-relative
            free = scene.poses(smooth_poses(P, float(cfg["free_sigma_frames"])))  # human-like, smoothed in time
            palm_free.append(free)
            palm[:, k] = near
            near_all[:, k] = near
            palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * free[:, :3, 3]
            palm[:, k, :3, :3] = blend_rotations(near[:, :3, :3], free[:, :3, :3], 1 - a)
            palm_w[:, k] = float(cfg["palm_free_scale"]) + (1 - float(cfg["palm_free_scale"])) * a
        b = clip.body
        dirs = []
        for sd in ("left", "right"):
            jp = [b.positions[:, b.index(f"{sd}_{k}")] for k in ("shoulder", "elbow", "wrist")]
            dirs.append(np.stack([jp[1] - jp[0], jp[2] - jp[1]], 1))
        arm_dir = np.stack(dirs, 1)  # [T, 2 (left, right), 2 (upper arm, forearm), 3]
        arm_dir /= np.linalg.norm(arm_dir, axis=-1, keepdims=True)
        fq = np.asarray(order)  # actuated-joint indices of the finger columns
        fingers = np.clip(fingers, self.body.loco.q_min[fq], self.body.loco.q_max[fq])
        frames = self.body.frames(clip, params, palm, palm_w, fingers)
        fm = cfg["finger_mode"]
        pads = None
        pscale = None
        palm_w0 = np.array(frames["palm_w"])  # the smoothing keeps these palm weights
        if fm != "frozen":
            pads = self.pad_setup(clip, P_all, fingers, cblend, blend)
            t3 += pads["compile_s"] + pads["prep_s"]
            pscale = 1.0 - cblend * (1.0 - float(cfg["joint_palm_scale"]))
            if fm == "joint":
                frames["palm_w"] = np.ascontiguousarray(palm_w0 * pscale)
        if pads is not None:
            self.set_pads(frames, pads, near_all, moved(clip.part_poses(), delta), weight=True)
        lf = leg_smooth_frames(cfg, b, scene.scale, names, self.body.loco.q_min, self.body.loco.q_max)
        smooth_frames = {"arm_dir": arm_dir, "pelvis_xy": scene.scale * b.positions[:, b.index("pelvis"), :2]}
        if float(cfg["smooth_w_trunk_deg"]) > 0:
            smooth_frames["trunk_rmat"] = self.body.trunk_targets(frames)
        if float(cfg["arm_dir_held_scale"]) != 1.0:
            lift = self.lift_weight(clip)
            if clip.articulated or len(clip.parts) != 1 or cfg["feedback"] == "none":
                lift = np.zeros_like(lift)
            follow = np.clip(blend - cblend[:, ::-1], 0.0, 1.0) * lift[:, None]
            follow = np.maximum(follow, (1.0 - cblend) * follow[:, ::-1])
            from scipy.ndimage import gaussian_filter1d

            sg = float(cfg["arm_dir_held_sigma_frames"])
            if sg > 0:
                follow = np.minimum(follow, gaussian_filter1d(follow, sg, axis=0, mode="nearest"))
            m = 1.0 + (float(cfg["arm_dir_held_scale"]) - 1.0) * follow[:, ::-1]
            smooth_frames["arm_dir_w2"] = np.ascontiguousarray(m ** 2)
        smooth_frames.update(lf)
        torso_off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
        smooth_frames.update(elbow_smooth_frames(cfg, b, torso_off, blend))
        smooth_frames.update(head_still.smooth_frames(cfg, b, scene.scale, clip.fps))
        return {
            "names": names, "fingers": fingers, "palm": palm, "blend": blend, "cblend": cblend,
            "near_all": near_all, "P_all": P_all, "palm_free": palm_free, "frames": frames,
            "pads": pads, "pscale": pscale, "palm_w0": palm_w0, "smooth_frames": smooth_frames,
            "prep_s": time.perf_counter() - t3,
        }

    def _apply_topology_and_head_turn(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray,
                                      st: dict[str, Any], timing: dict[str, float], diag: dict[str, Any]
                                      ) -> tuple[HOIInput, np.ndarray, dict[str, Any] | None]:
        """Optional body-only pass (no palm targets) for head-phase rotation and Laplacian object topology."""
        cfg = self.config
        frames, smooth_frames = st["frames"], st["smooth_frames"]
        palm, near_all, blend, P_all, palm_free = st["palm"], st["near_all"], st["blend"], st["P_all"], st["palm_free"]
        hw0 = None
        if cfg["head_relation"] and self._head is not None and float(cfg["head_turn"]) > 0:
            hw0 = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - clip.body.positions[:, clip.body.index("head")], axis=1),
                                 float(cfg["head_near_m"]), float(cfg["head_far_m"]))
            if hw0.max() <= 0:
                hw0 = None
        if not cfg["object_topology"] and hw0 is None:
            return clip, delta, None
        fb = dict(frames)
        fb["palm_w"] = np.zeros_like(frames["palm_w"])
        if "pad_w" in fb:
            fb["pad_w"] = np.zeros_like(fb["pad_w"])
        T = clip.num_frames
        stride = max(int(cfg.get("topo_stride", 1)), 1)
        if cfg.get("topo_mode", "full") == "decimated" and stride > 1 and T > 2:
            sub = np.arange(0, T, stride, dtype=np.int64)
            if sub[-1] != T - 1:
                sub = np.append(sub, T - 1)
            q_sub, tb_topo = self.body.solve({k: v[sub] for k, v in fb.items()}, clip.fps, second=False, select=False)
            q_b = _interp_frames(sub, q_sub, T)
            q_b[:, 3:7] /= np.linalg.norm(q_b[:, 3:7], axis=1, keepdims=True)
        else:
            q_b, tb_topo = self.body.solve(fb, clip.fps, second=False, select=False)
        if "trunk_rmat" in smooth_frames:
            tkey = ("trunk_fk",)
            if tkey not in self.body._compiled:
                tj = self.body.trunk_joints
                rb = self.body.robot
                self.body._compiled[tkey] = RowProgram(lambda x: rb.joint_to_world_transforms(x)[tj, :3, :3],
                                                       (np.zeros(rb.nq),))
            smooth_frames["trunk_rmat"] = np.ascontiguousarray(np.asarray(self.body._compiled[tkey](q_b)))
        th2 = time.perf_counter()

        def retarget_palms(rot: bool) -> None:
            for k in range(2):
                near = moved(P_all[k], delta)
                a = blend[:, k]
                near_all[:, k] = near
                palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
                if rot:
                    palm[:, k, :3, :3] = blend_rotations(near[:, :3, :3], palm_free[k][:, :3, :3], 1 - a)
            frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
            frames["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])

        if hw0 is not None and not clip.articulated:
            self._turn_R = None
            Eh, dh_ = self.head_turn(clip, q_b, hw0)
            turned = rotated_clip(clip, Eh)
            d_t = place_object(turned, scene)
            fit, fit_diag = self.head_offset(turned, scene, d_t, q_b, capped=False)
            dh_["head_turn"] = ("applied" if fit is not None and not fit_diag.get("head_relation", "").startswith("skipped")
                                else "dropped: no fit")
            diag.update(dh_)
            if dh_["head_turn"] != "applied":
                self._turn_R = None
            else:
                clip = turned
                P_all[:] = [Eh @ P for P in P_all]
                delta = d_t
                retarget_palms(True)
        if cfg["object_topology"]:
            held = np.max(blend, axis=1)
            dt, dtd = self.topology_offset(clip, scene, delta, q_b, held)
            diag.update(dtd)
            if dt is not None:
                delta = delta + dt
                delta[:, 2] += support_lift(clip, scene, delta)
                retarget_palms(False)
        st["prep_s"] += time.perf_counter() - th2
        timing["topology_body_solve_s"] = tb_topo["solve_s"]
        return clip, delta, tb_topo

    def _apply_head_relation(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray, q: np.ndarray,
                             hw: np.ndarray, st: dict[str, Any], tb: dict[str, Any], diag: dict[str, Any],
                             again: Any) -> tuple[np.ndarray, np.ndarray]:
        """Head-phase object offset, torso pin and iterative head-clearance repushes."""
        cfg = self.config
        frames, palm, near_all, blend = st["frames"], st["palm"], st["near_all"], st["blend"]
        P_all, palm_free = st["P_all"], st["palm_free"]
        th = time.perf_counter()
        dh, hd = self.head_offset(clip, scene, delta, q)
        diag.update(hd)
        if dh is not None:
            delta = delta + dh
            Tt, _ = self.head_frames(q)
            Ts = smooth_poses(Tt, float(cfg["head_pin_sigma_frames"]))
            frames["head_pos"] = np.ascontiguousarray((np.einsum("tij,j->ti", Ts[:, :3, :3], self._head["center"]) + Ts[:, :3, 3])[:, None])
            frames["head_rmat"] = np.ascontiguousarray(Ts[:, None, :3, :3])
            frames["head_w"] = np.ascontiguousarray(hw[:, None])
            for k in range(2):
                near = moved(P_all[k], delta)
                a = blend[:, k]
                near_all[:, k] = near
                palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
            frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
            frames["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])
        st["prep_s"] += time.perf_counter() - th
        # head_preplace: the head offset rides on pass 2 (second_pass) instead of a full re-solve, unless pass 2
        # would return pass 1 as is (no selected pair and pass 1 already ran every step)
        pass2_noop = self.body._last_mask is None and self.body._pass1_steps() == int(cfg["steps_per_frame"])
        preplaced = bool(cfg["head_preplace"]) and not pass2_noop
        q = again(q, (dh is not None) and not preplaced, delta)
        if dh is not None:
            for r in range(int(cfg["head_rounds"])):
                th = time.perf_counter()
                extra = self.head_repush(clip, delta, q, hw > 0)
                extra_mm = 1e3 * np.linalg.norm(extra, axis=1)
                diag[f"head_repush_mm_max_{r}"] = float(extra_mm.max())
                if extra_mm.max() < 1.0:
                    st["prep_s"] += time.perf_counter() - th
                    break
                delta = delta + extra
                for k in range(2):
                    near = moved(P_all[k], delta)
                    a = blend[:, k]
                    near_all[:, k] = near
                    palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
                frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
                st["prep_s"] += time.perf_counter() - th
                thresh_mm = float(cfg["head_repush_resolve_mm"])
                if extra_mm.max() < thresh_mm:
                    break
                if cfg["head_preplace"]:
                    act = np.flatnonzero(extra_mm >= min(1.0, thresh_mm))
                    win = np.zeros(len(q), dtype=bool)
                    win[max(0, int(act[0]) - 8):min(len(q), int(act[-1]) + 1 + 8)] = True
                    q = again(q, True, delta, window=win)
                else:
                    q = again(q, True, delta)
        return delta, q

    def _collect_palm_diagnostics(self, clip: HOIInput, achieved: np.ndarray, palm: np.ndarray,
                                  stage1_parts: np.ndarray, part_poses: np.ndarray,
                                  floating_given: bool, diag: dict[str, Any]) -> None:
        """Record palm-tracking residuals and palm-in-part errors against the floating-hand solve."""
        T = clip.num_frames
        for k, side in enumerate(SIDES):
            fh = self._last_floating.get(side) if not floating_given else None
            m = np.asarray(clip.contact_frames[side], dtype=bool)
            if fh is None or not m.any():
                continue
            idx = np.arange(T)
            for tag, Pp in (("body", stage1_parts), ("final", part_poses)):
                X = np.linalg.inv(Pp[idx, fh.part_index]) @ achieved[:, k]
                pe = np.linalg.norm(X[:, :3, 3] - fh.palm_in_part[:, :3, 3], axis=1)[m] * 1e3
                Rr = np.einsum("tji,tjk->tik", X[:, :3, :3], fh.palm_in_part[:, :3, :3])
                re = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))[m]
                diag[f"{side}_palm_vs_floating_{tag}_mm_mean"] = float(pe.mean())
                diag[f"{side}_palm_vs_floating_{tag}_mm_max"] = float(pe.max())
                diag[f"{side}_palm_vs_floating_{tag}_deg_mean"] = float(re.mean())
                diag[f"{side}_palm_vs_floating_{tag}_deg_max"] = float(re.max())
        for k, side in enumerate(SIDES):
            m = np.asarray(clip.contact_frames[side], dtype=bool)
            err = np.linalg.norm(achieved[:, k, :3, 3] - palm[:, k, :3, 3], axis=1) * 1e3
            diag[f"{side}_palm_err_mm_contact_p50"] = float(np.median(err[m])) if m.any() else None
            diag[f"{side}_palm_err_mm_contact_max"] = float(err[m].max()) if m.any() else None
            diag[f"{side}_palm_err_mm_all_p50"] = float(np.median(err))
            Rr = np.einsum("tji,tjk->tik", achieved[:, k, :3, :3], palm[:, k, :3, :3])
            ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            diag[f"{side}_palm_err_deg_contact_p50"] = float(np.median(ang[m])) if m.any() else None
            diag[f"{side}_palm_err_deg_contact_max"] = float(ang[m].max()) if m.any() else None

    def retarget(self, clip: HOIInput, floating: dict[str, np.ndarray] | None = None) -> HOIResult:
        """``floating``: precomputed stage-2 solutions (tests, ablations); their time is then not counted."""
        self._setup()
        cfg = self.config
        self.body.full_rows = self.body._floor_cap is None  # the floor-row cap is tried on every clip
        self._turn_R = None
        clip_in = clip
        # the head and topology FK programs, compiled here so that they fall outside the timed stages
        fk_compile_s = self._head_program(clip.num_frames) if cfg["head_relation"] else 0.0
        fk_compile_s += self._topo_compile() if cfg["object_topology"] else 0.0
        timing: dict[str, float] = {}
        diag: dict[str, Any] = {}
        # stage 1: initial scene map and object placement
        t0 = time.perf_counter()
        scene, params = self.scene_map(clip)
        delta = place_object(clip, scene)
        timing["scene_solve_s"] = time.perf_counter() - t0
        # stage 2: floating hands
        floating_given = floating is not None
        if floating is None:
            floating, t2, d2 = self.floating_hands(clip)
            timing.update(t2)
            diag.update(d2)
            maps = map_count()
            if maps is not None and maps > max((map_limit() or 65_530) - 8_000, 8_000):
                self._floating.release_programs()
                gc.collect()
        else:
            timing.update({f"{s}_hand_solve_s": 0.0 for s in SIDES})
            diag["floating"] = "given"
        # stage 3: build targets, optional topology/head-turn, per-frame passes, smoothing and tracking
        st = self._build_stage3_targets(clip, scene, params, delta, floating)
        clip, delta, tb_topo = self._apply_topology_and_head_turn(clip, scene, delta, st, timing, diag)
        frames, pads = st["frames"], st["pads"]
        near_all, blend, cblend, palm = st["near_all"], st["blend"], st["cblend"], st["palm"]

        def update_pads(cur_delta: np.ndarray, weight: bool = True) -> None:
            if pads is not None:
                self.set_pads(frames, pads, near_all, moved(clip.part_poses(), cur_delta), weight=weight)

        hw = None
        if cfg["head_relation"] and self._head is not None:
            hw = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - clip.body.positions[:, clip.body.index("head")], axis=1),
                                float(cfg["head_near_m"]), float(cfg["head_far_m"]))
        head = hw is not None and hw.max() > 0
        update_pads(delta, weight=False)
        q, tb = self.body.solve(frames, clip.fps, second=not head)
        if tb_topo is not None:
            tb["solve_s"] += tb_topo["solve_s"]
            tb["compile_s"] += tb_topo["compile_s"]

        def again(q_cur: np.ndarray, moved_targets: bool, cur_delta: np.ndarray,
                  window: np.ndarray | None = None) -> np.ndarray:
            update_pads(cur_delta, weight=False)
            if moved_targets:
                q_next, tb2 = self.body.resolve(frames, clip.fps, q_cur, window=window)
            else:
                q_next, tb2 = self.body.second_pass(frames, clip.fps, q_cur)
            tb["solve_s"] += tb2["solve_s"]
            tb["compile_s"] += tb2["compile_s"]
            if moved_targets:
                tb["head_resolve_s"] = tb.get("head_resolve_s", 0.0) + tb2["solve_s"]
            for key in ("pass2_s", "init_iters_pass2", "sc_link_pairs", "floor_rows", "floor_gap_m", "floor_rows_resolve_s"):
                if key in tb2:
                    tb[key] = tb2[key]
            return q_next

        if head:
            delta, q = self._apply_head_relation(clip, scene, delta, q, hw, st, tb, diag, again)
        pre = None
        fm = cfg["finger_mode"]
        if cfg["smooth"]:
            loco = self.body.loco
            from extreme_motion_retargeting.tasks.locomotion.engine import contact_weights

            cl = loco.config.contact_lock
            foot_w = contact_weights(loco.foot_contacts(clip.body), cl.min_frames, cl.blend_frames)
            q, ts = self.body.smooth(q, {**frames, **st["smooth_frames"], "palm_w": st["palm_w0"]}, foot_w, clip.fps)
            tb["solve_s"] += ts["smooth_s"]
            tb["compile_s"] += ts["smooth_compile_s"]
            tb["smooth_s"] = ts["smooth_s"]
            if fm == "joint":
                tf = time.perf_counter()
                q = self.body.smooth_fingers(q, clip.fps)
                tb["solve_s"] += time.perf_counter() - tf
            if fm != "frozen":
                pre = self._stage4(clip, clip_in, q, near_all, blend, cblend, delta, scene)
                frames["fingers_track"] = np.ascontiguousarray(q[:, self.body.finger_q] if fm == "joint" else frames["fingers"])
                frames["palm_w"] = np.ascontiguousarray(st["palm_w0"] * st["pscale"])
                self.set_pads(frames, pads, near_all, pre["part_poses"], E=pre["E"], hold=pre["hold"])
            q, tt = self.body.track(q, frames, clip.fps)
            q = np.array(q)
            nqf = self.body.robot.nq_floating
            q[:, nqf:] = np.clip(q[:, nqf:], self.body.loco.q_min, self.body.loco.q_max)
            tb["solve_s"] += tt["track_s"]
            tb["compile_s"] += tt["track_compile_s"]
            tb["track_s"] = tt["track_s"]
        timing["body_solve_s"] = tb["solve_s"]
        timing["body_compile_s"] = tb["compile_s"] + fk_compile_s + (pads["compile_s"] if pads is not None else 0.0)
        if pads is not None:
            diag["pad_spheres"] = [int(x) for x in pads["spheres"]]
        timing["body_prep_s"] = st["prep_s"]
        diag.update({f"body_{k}": v for k, v in tb.items() if k not in ("solve_s", "compile_s")})
        # stage 4 & diagnostics
        achieved = self.body.palm_poses(q)
        if pre is None:
            pre = self._stage4(clip, clip_in, q, near_all, blend, cblend, delta, scene, achieved=achieved)
        timing["feedback_solve_s"] = pre["feedback_s"]
        diag.update(pre["diag"])
        obj_poses, part_poses, stage1_parts = pre["obj_poses"], pre["part_poses"], pre["stage1_parts"]
        self._collect_palm_diagnostics(clip, achieved, palm, stage1_parts, part_poses, floating_given, diag)
        T = clip.num_frames
        solve_s = (timing["scene_solve_s"] + timing["right_hand_solve_s"] + timing["left_hand_solve_s"]
                   + timing["body_prep_s"] + timing["body_solve_s"] + timing["feedback_solve_s"])
        timing.update(solve_s=solve_s, frames=float(T), fps=T / solve_s if solve_s > 0 else float("inf"),
                      compile_s=timing["body_compile_s"] + timing.get("right_hand_compile_s", 0.0)
                      + timing.get("left_hand_compile_s", 0.0))
        parts = cfg[parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), clip.articulated)]
        meta = {
            "method": self.name, "scene_map": scene.to_dict(),
            "object_placement": "lowest point and horizontal centre mapped by the scene map; real size; human orientation",
            "object_offset_minus_map_mm": {
                "median": float(np.median(1e3 * np.linalg.norm(delta - (scene.points(clip.object_poses[:, :3, 3])
                                                                        - clip.object_poses[:, :3, 3]), axis=1))),
            },
            "body_config": self.body.loco.config.path, "hand": cfg["hand"], "preset": cfg["preset"],
            "dexterous_mode": "hand_mesh_object_mesh" if parts is not None else "hand_mesh_only",
            "object_parts": None if parts is None else Path(parts).name,
            "clip_params": params.to_dict(),
            "settings": {k: v for k, v in cfg.items() if k not in PARTS_SETTINGS},
        }
        tab = None if clip.table_poses is None else scene.poses(clip.table_poses)
        return HOIResult(
            robot=self.robot, method=self.name, clip=clip.name, fps=clip.fps, q=q, joint_names=st["names"],
            object_poses=obj_poses, object_scale=1.0,
            part_poses=part_poses, part_names=clip.part_names,
            table_poses=tab, table_scale=scene.scale, timing=timing, diagnostics=diag, meta=meta,
            extra={**{f"floating_q_{s}": q_s for s, q_s in floating.items()}, "object_offset": delta,
                   "palm_target": palm, "palm_blend": blend})


class HOIFastPipeline(HOIPipeline):
    """Tier-2 fast whole-body HOI retargeting cascade (:meth:`HOIConfig.fast`)."""

    name = "hand_first_fast"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | HOIConfig | None = None) -> None:
        self.robot = robot
        if isinstance(config, HOIConfig):
            self.settings = HOIConfig.from_dict(config.to_dict(), robot=robot)
        else:
            self.settings = HOIConfig.fast(config, robot=robot)
        self.config: dict[str, Any] = self.settings.to_dict()
        self._ready = False


__all__ = [
    "DEFAULTS",
    "BodyStage",
    "HOIConfig",
    "HOIFastPipeline",
    "HOIPipeline",
    "contact_blend",
    "place_object",
    "smooth_off_contact",
]
