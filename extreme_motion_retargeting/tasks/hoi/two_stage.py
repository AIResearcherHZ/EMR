"""Two-stage HOI solver (:class:`TwoStagePipeline`, registered as ``"two_stage"``, alias ``"arch_b"``): hand plan first, one body solve, fingers refit.

The module was ``tasks/hoi/pipeline_b.py`` and the class ``ArchBPipeline`` up to 0.1.8; both names still work
(``pipeline_b`` is this module under its old name, ``ArchBPipeline`` an alias of :class:`TwoStagePipeline`).

1. **Scene** (:meth:`TwoStagePipeline.scene_map`): the uniform scale ``s = robot_leg / human_leg`` and floor drop
   of ``hand_first``; the real-size object placed by :func:`~extreme_motion_retargeting.tasks.hoi.object_stage.place_object`.
2. **Hand plan**: ``HandStage.solve`` (``tasks/hoi/hand_stage.py``) gives a ``HandPlan``: fingers, the palm in
   its contacted part's frame, the free-hand palm, blend and contact ramps and the hands' collision spheres.
3. **Body**: ``BodySolver.solve`` (``tasks/hoi/body_solver.py``, with ``ObjectModel`` of ``tasks/hoi/held_object.py``)
   gives the body configuration, the achieved palms and the object's part poses.
4. **Refit**: ``HandStage.refit`` re-wraps the fingers at the achieved palm where it misses the plan by more
   than ``refit_mm`` / ``refit_deg`` on frames whose palm target is fully object-relative; the change it makes
   is smoothed over time (:func:`refit_fingers`, ``refit_sigma_frames``).
5. **Merge**: body joints and fingers (inside the hand joint limits) into the HOI robot's joint order, an
   :class:`~extreme_motion_retargeting.tasks.hoi.types.HOIResult` with ``timing["solve_s"]``.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.hoi.config import TwoStageConfig, load_body_config
from extreme_motion_retargeting.tasks.hoi.floating import PARTS_SETTINGS, parts_setting
from extreme_motion_retargeting.tasks.hoi.object_stage import human_leg, moved, place_object
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap, floating_q, mirror_pose
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput, HOIResult

FULL_TARGET = 0.999


def plan_targets(plan: Any, part_poses: np.ndarray) -> np.ndarray:
    """``[T, 2, 4, 4]`` the plan's object-relative palms on the robot's parts ``part_poses [T, P, 4, 4]``."""
    T = len(part_poses)
    idx = np.arange(T)
    return np.stack([part_poses[idx, np.asarray(plan.part)[:, k]] @ np.asarray(plan.palm_in_part)[:, k]
                     for k in range(2)], axis=1)


def pose_errors(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position (mm) and rotation (deg) differences of poses ``A`` and ``B`` ``[..., 4, 4]``."""
    pos = 1e3 * np.linalg.norm(A[..., :3, 3] - B[..., :3, 3], axis=-1)
    Rr = np.einsum("...ji,...jk->...ik", A[..., :3, :3], B[..., :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)))
    return pos, ang


def refit_fingers(plan: np.ndarray, refit: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """``[T, 2, F]`` the plan's fingers plus the refit's change on the frames ``mask [T, 2]``, smoothed by a Gaussian
    of ``sigma`` frames (zero off the mask): each refit frame is solved on its own, so its change is noisy from
    frame to frame and steps where the mask starts and ends."""
    from scipy.ndimage import gaussian_filter1d

    d = np.where(np.asarray(mask, bool)[..., None], np.asarray(refit) - plan, 0.0)
    if sigma > 0:
        d = gaussian_filter1d(d, float(sigma), axis=0, mode="constant")
    return plan + d


def merge_q(q_body: np.ndarray, body_names: list[str], fingers: np.ndarray, hand_names: list[str],
            joint_names: list[str], hand_name: Any,
            followers: tuple[tuple[str, int, tuple[float, ...]], ...] = ()) -> np.ndarray:
    """``[T, 7 + n]`` in ``joint_names`` order: the base and ``body_names`` columns of ``q_body``, then the
    fingers ``[T, 2, F]`` (hand joint order ``hand_names``; ``hand_name(n, side)`` gives the robot joint) and
    the hand's coupled joints (``followers``: :func:`~extreme_motion_retargeting.robots.hoi_robot.hand_followers`,
    RP Hand's PIPs and thumb IP), each on its law of its source finger column.
    Fingers overwrite body columns of the same joint; every joint must be covered."""
    from extreme_motion_retargeting.robots.hoi_robot import follower_value

    q_body = np.asarray(q_body, dtype=np.float64)
    col = {n: i for i, n in enumerate(joint_names)}
    out = np.zeros((len(q_body), 7 + len(joint_names)))
    out[:, :7] = q_body[:, :7]
    seen = np.zeros(len(joint_names), dtype=bool)
    for j, n in enumerate(body_names):
        out[:, 7 + col[n]] = q_body[:, 7 + j]
        seen[col[n]] = True
    for k, side in enumerate(SIDES):
        for j, n in enumerate(hand_names):
            c = col[hand_name(n, side)]
            out[:, 7 + c] = fingers[:, k, j]
            seen[c] = True
        for n, j, coef in followers:
            c = col[hand_name(n, side)]
            out[:, 7 + c] = follower_value(coef, fingers[:, k, j])
            seen[c] = True
    if not seen.all():
        raise ValueError(f"two_stage: joints without a value: {[n for n, s in zip(joint_names, seen, strict=True) if not s]}")
    return out


def plan_floating_q(plan: Any, clip: HOIInput, hand_mirror: np.ndarray) -> dict[str, np.ndarray]:
    """Per side ``[T, 6 + F]`` floating-hand configurations of the plan in that hand's scene (the left one
    mirrored): the evaluator's palm-vs-floating reference (``extra_floating_q_<side>``)."""
    palms = plan_targets(plan, clip.part_poses())
    out = {}
    for k, side in enumerate(SIDES):
        P = mirror_pose(palms[:, k], hand_mirror) if side == "left" else palms[:, k]
        out[side] = floating_q(P, np.asarray(plan.fingers)[:, k])
    return out


class TwoStagePipeline:
    """The two-stage HOI solver (module docstring). ``config`` overrides
    :class:`~extreme_motion_retargeting.tasks.hoi.config.TwoStageConfig`."""

    name = "two_stage"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | TwoStageConfig | None = None) -> None:
        self.robot = robot
        overrides = config.to_dict() if isinstance(config, TwoStageConfig) else config
        self.settings = TwoStageConfig.from_dict(overrides, robot=robot)
        self.config: dict[str, Any] = self.settings.to_dict()
        self._ready = False

    # ------------------------------------------------------------------ set-up (not timed)
    def _setup(self) -> None:
        if self._ready:
            return
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_followers
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid
        from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver
        from extreme_motion_retargeting.tasks.hoi.hand_stage import HandStage
        from extreme_motion_retargeting.tasks.locomotion.engine import chain_length

        cfg = self.config
        self.hoi_cfg = HOIRobotConfig.load(self.robot)
        self.joint_names = list(HumanoidConfig.load(self.robot).joint_names)
        self.loco_cfg = load_body_config(cfg["body_config"])
        body = load_humanoid(self.loco_cfg.robot, spheres="none")
        tfs0 = body.zero_pose_transforms()
        self.robot_leg = float(np.mean([chain_length([body.link_position(p, tfs0) for p in chain])
                                        for chain in self.loco_cfg.scaling.leg.robot]))
        self.ankle_height = float(body.config.ankle_height)
        self.hands = HandStage(self.robot, cfg)
        self.body = BodySolver(self.robot, cfg)
        self.hand_joint_names = list(self.hands.joint_names)
        full = load_humanoid(self.robot, spheres="none")
        names = list(full.joint_names)
        cols = [[names.index(self.hoi_cfg.hand_name(n, s)) for n in self.hand_joint_names] for s in SIDES]
        lo = np.asarray(full.robot.actuated_joint_lower_limits, dtype=np.float64)[cols]
        hi = np.asarray(full.robot.actuated_joint_upper_limits, dtype=np.float64)[cols]
        # the sources of coupled joints (RP Hand) within the range that keeps their followers inside their own
        # limits (RobotHand.q_lower / q_upper), as hand_first clips them; hands without couplings keep the URDF's
        hand = self.hands.solver.hand
        self.followers = hand_followers(hand)
        for j in sorted({j for _, j, _ in self.followers}):
            lo[:, j] = np.maximum(lo[:, j], float(hand.q_lower[j]))
            hi[:, j] = np.minimum(hi[:, j], float(hand.q_upper[j]))
        self.finger_limits = (lo, hi)
        self._ready = True

    def scene_map(self, clip: HOIInput) -> tuple[SceneMap, Any]:
        """``hand_first``'s scene map (``s`` = robot leg / human leg, floor drop from the rest ankle height) and
        the locomotion clip parameters with that uniform scale."""
        from extreme_motion_retargeting.tasks.locomotion.engine import ClipParams

        body = clip.body
        s = self.robot_leg / human_leg(body)
        ankle = float(np.mean([body.rest_height(a) for a in self.loco_cfg.floor.human_ankles]))
        dz = s * (ankle + body.floor_z) - self.ankle_height
        return SceneMap(s, (0.0, 0.0, -dz)), ClipParams(s, s, dz, None, None, ankle)

    # ------------------------------------------------------------------ stages
    def _release_hand_programs(self) -> None:
        from extreme_motion_retargeting.solvers.block_programs import map_count

        maps = map_count()
        if maps is None or maps > self.body.map_budget:
            self.hands.release_programs()
            import jax

            jax.clear_caches()
            gc.collect()

    def refit_mask(self, plan: Any, achieved: np.ndarray, part_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``[T, 2]`` frames to refit: palm target fully object-relative and the achieved palm off the plan's by
        more than ``refit_mm`` or ``refit_deg``; with the position (mm) and rotation (deg) misses."""
        pos, ang = pose_errors(achieved, plan_targets(plan, part_poses))
        full = np.asarray(plan.blend) >= FULL_TARGET
        mask = full & ((pos > float(self.config["refit_mm"])) | (ang > float(self.config["refit_deg"])))
        return mask, pos, ang

    def _refit(self, clip: HOIInput, plan: Any, body: Any) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
        """The fingers ``[T, 2, F]`` after :meth:`HandStage.refit` on the :meth:`refit_mask` frames
        (:func:`refit_fingers`), its solve and compile seconds, and the palm-miss diagnostics."""
        fingers = np.asarray(plan.fingers, dtype=np.float64)
        mask, pos, ang = self.refit_mask(plan, body.achieved_palm, body.object_poses)
        full = np.asarray(plan.blend) >= FULL_TARGET
        diag: dict[str, Any] = {}
        for k, side in enumerate(SIDES):
            m = full[:, k]
            diag[f"{side}_palm_miss_mm_mean"] = float(pos[m, k].mean()) if m.any() else None
            diag[f"{side}_palm_miss_deg_mean"] = float(ang[m, k].mean()) if m.any() else None
            diag[f"{side}_refit_frames"] = int(mask[:, k].sum())
        if not self.config["refit"] or not mask.any():
            diag["refit"] = "off" if not self.config["refit"] else "no misses"
            return fingers, {"solve_s": 0.0, "compile_s": 0.0}, diag
        out = self.hands.refit(clip, plan, body.achieved_palm, mask, part_poses=body.object_poses)
        t0 = time.perf_counter()
        fingers = refit_fingers(fingers, out, mask, float(self.config["refit_sigma_frames"]))
        diag["refit"] = "applied"
        rt = self.hands.last_refit
        return fingers, {"solve_s": rt["solve_s"] + time.perf_counter() - t0, "compile_s": rt["compile_s"]}, diag

    # ------------------------------------------------------------------ retarget
    def retarget(self, clip: HOIInput) -> HOIResult:
        self._setup()
        cfg = self.config
        timing: dict[str, float] = {}
        diag: dict[str, Any] = {}
        t0 = time.perf_counter()
        scene, params = self.scene_map(clip)
        delta = place_object(clip, scene)
        placed = moved(clip.part_poses(), delta)
        timing["scene_solve_s"] = time.perf_counter() - t0
        plan = self.hands.solve(clip, scene)
        timing["hand_solve_s"] = float(plan.solve_s)
        timing["hand_compile_s"] = float(plan.diagnostics.get("compile_s", 0.0))
        diag.update({f"hand_{k}": v for k, v in plan.diagnostics.items() if k != "compile_s"})
        self._release_hand_programs()
        body = self.body.solve(clip, scene, params, plan, placed)
        bt = dict(body.timing)
        timing["body_solve_s"] = float(bt.pop("solve_s"))
        timing["body_compile_s"] = float(bt.pop("compile_s", 0.0))
        timing.update({f"body_{k}": float(v) for k, v in bt.items()})
        diag.update({f"body_{k}": v for k, v in body.diagnostics.items()})
        fingers, rt, rd = self._refit(clip, plan, body)
        timing["refit_solve_s"], timing["refit_compile_s"] = rt["solve_s"], rt["compile_s"]
        diag.update(rd)
        fingers = np.clip(fingers, *self.finger_limits)
        q = merge_q(body.q_body, list(body.joint_names), fingers, self.hand_joint_names, self.joint_names,
                    self.hoi_cfg.hand_name, self.followers)
        T = clip.num_frames
        solve_s = timing["scene_solve_s"] + timing["hand_solve_s"] + timing["body_solve_s"] + timing["refit_solve_s"]
        timing.update(solve_s=solve_s, frames=float(T), fps=T / solve_s if solve_s > 0 else float("inf"),
                      compile_s=timing["hand_compile_s"] + timing["body_compile_s"] + timing["refit_compile_s"])
        parts = cfg[parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), clip.articulated)]
        meta = {
            "method": self.name, "scene_map": scene.to_dict(),
            "body_config": self.loco_cfg.path, "hand": cfg["hand"], "preset": cfg["preset"],
            "dexterous_mode": "hand_mesh_object_mesh" if parts is not None else "hand_mesh_only",
            "object_parts": None if parts is None else Path(parts).name,
            "clip_params": params.to_dict(),
            "settings": {k: v for k, v in cfg.items() if k not in PARTS_SETTINGS},
        }
        objects = np.asarray(body.object_poses, dtype=np.float64)
        tab = None if clip.table_poses is None else scene.poses(clip.table_poses)
        extra = {f"floating_q_{s}": v for s, v in plan_floating_q(plan, clip, self.hoi_cfg.hand_mirror).items()}
        extra.update(object_offset=delta, palm_target=np.asarray(body.palm_target), palm_blend=np.asarray(plan.blend),
                     palm_achieved=np.asarray(body.achieved_palm))
        return HOIResult(robot=self.robot, method=self.name, clip=clip.name, fps=clip.fps, q=q,
                         joint_names=list(self.joint_names), object_poses=objects[:, 0], object_scale=1.0,
                         part_poses=objects, part_names=clip.part_names, table_poses=tab, table_scale=scene.scale,
                         timing=timing, diagnostics=diag, meta=meta, extra=extra)


# The names up to 0.1.8 (the method's development name was ``arch_b``): the class, kept as an alias, and the
# settings class this module used to import (``from ...pipeline_b import ArchBConfig``).
ArchBPipeline = TwoStagePipeline
ArchBConfig = TwoStageConfig

__all__ = ["ArchBPipeline", "TwoStagePipeline", "merge_q", "plan_floating_q", "plan_targets", "pose_errors",
           "refit_fingers"]
