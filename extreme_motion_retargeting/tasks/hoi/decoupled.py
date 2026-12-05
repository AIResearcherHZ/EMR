"""Reference HOI method ``decoupled``: body and fingers solved apart, no coupling.

The paper's ablation with body and hands solved independently (a lower bound of the HOI comparison);
it is deliberately left untuned.

1. Body: EMR's locomotion solve (:class:`~extreme_motion_retargeting.tasks.locomotion.LocomotionRetargeter`,
   ``smplx -> <the robot's body>`` (``unitree_g1``; ``roboparty_rp1``) with its default config: uniform
   scale ``s``, floor CBF, no self-collision CBF) on the clip's SMPL-X body; the body's joints and
   floating base.
2. Fingers: the base's floating-hand solve on each hand
   (:class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver`: the dexterous task's
   :class:`~extreme_motion_retargeting.tasks.dexterous.pipeline.DexterousPipeline`, the registered
   ``mano -> sharpa_wave`` objective). It follows the dexterous task's mode: with ``object_parts``
   (a folder of convex decompositions, ``<dir>/<object>/collision.json``; ARCTIC:
   ``object_parts_arctic``, ``<dir>/<object>/<body>/``) the "Hand mesh + Object mesh" mode, preset
   ``surface`` (``variant``; ``"keypoints"``, the Keypoints + Object mesh method, and ``"fast"`` are
   accepted too; hard penetration test 4.5 mm); without, "Hand mesh only" (``variant_without_parts``,
   ``fast`` on the per-frame pseudo-object). The left hand is solved in
   its mirrored scene; its joint angles carry over to the mirrored left robot hand unchanged.
3. Assembly: the finger angles are copied onto the body's wrists (the floating wrist pose of step 2
   is dropped); coupled finger joints (RP Hand's followers) get their law's angle. The object and the
   table are moved by the body's scene map ``x -> s x - dz e_z``
   (:class:`~extreme_motion_retargeting.tasks.hoi.scene.SceneMap`); the object keeps its real size,
   the table is scaled by ``s``; every part moves with the map, so an articulated object keeps the
   human's articulation.

Timing: ``solve_s`` = body solve + both hands' solves (compile, set-up and anchor extraction
excluded; the surface preset's keypoint prior is part of a hand's solve); the stages' own times are
kept as ``body_solve_s``, ``right_hand_solve_s``, ``left_hand_solve_s``. The floating-hand solutions are
kept as ``extra_floating_q_<side>`` (``[T, 6 + n]`` in that hand's scene, mirrored for the left; the
evaluator's palm-pose rows compare against them).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
from extreme_motion_retargeting.tasks.hoi.floating import parts_setting
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput, HOIResult

DEFAULTS: dict[str, Any] = {
    "body_robot": "unitree_g1",
    "hand": "sharpa_wave",
    "variant": "surface",  # floating-hand preset with object parts (the dexterous task's "Hand mesh + Object mesh")
    "variant_without_parts": "fast",  # "Hand mesh only" (no object parts for the clip)
    "couple": "auto",  # the floating helper's coupled second pass: "auto" (only when the hands overlap > 5 mm), True, False
    "object_parts": None,  # folder of convex parts of GRAB objects (runtime path; stored by name only)
    "object_parts_arctic": None,  # the same for ARCTIC, one folder per body: <dir>/<object>/<body>/
    "object_parts_humoto": None,  # the same for HUMOTO (never GRAB's folder: the datasets share object names)
    "object_max_planes": 32,
    "delta_max_mm_with_parts": 4.5,
}


class DecoupledMethod:
    """See the module docstring. ``config`` overrides :data:`DEFAULTS`."""

    name = "decoupled"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | None = None) -> None:
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

        self.robot = robot
        hoi = HOIRobotConfig.load(robot)
        # the robot's own body and hand (unitree_g1_sharpa_wave: DEFAULTS' unitree_g1 and sharpa_wave)
        self.config = {**DEFAULTS, "body_robot": hoi.body, "hand": hoi.hand, **(config or {})}
        self._loco = None
        self._floating = None  # FloatingHandSolver (the floating property)

    # ------------------------------------------------------------------ set-up (not timed)
    def _setup(self) -> None:
        if self._loco is not None:
            return
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
        from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver
        from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

        cfg = self.config
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

        self.robot_cfg = HumanoidConfig.load(self.robot)
        self.hoi_cfg = HOIRobotConfig.load(self.robot)
        # the body config with HOI's floor and self-collision settings (config.load_body_config)
        from extreme_motion_retargeting.tasks.hoi.config import load_body_config

        body = HumanoidConfig.load(cfg["body_robot"]).name
        # no self-collision: the reference method's body stage (explicit: the locomotion default is on)
        self._loco = LocomotionRetargeter(cfg["body_robot"], load_body_config(f"smplx_to_{body}"), human_model="smplx",
                                          self_collision=False)
        self._floating = FloatingHandSolver(cfg["hand"], object_parts=cfg["object_parts"],
                                            object_parts_arctic=cfg["object_parts_arctic"],
                                            object_parts_humoto=cfg["object_parts_humoto"],
                                            max_planes=int(cfg["object_max_planes"]),
                                            delta_max_mm_with_parts=float(cfg["delta_max_mm_with_parts"]),
                                            robot=self.robot)  # the overlap check on this robot's hands

    @property
    def floating(self) -> Any:
        """The :class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver` of the hands."""
        self._setup()
        return self._floating

    def preset(self, clip: HOIInput, side: str) -> str:
        """The floating-hand preset of a hand: ``variant`` with the clip's object parts, else
        ``variant_without_parts``."""
        self._setup()
        has_parts = self.floating.parts_dir(clip, side) is not None
        return self.config["variant" if has_parts else "variant_without_parts"]

    # ------------------------------------------------------------------ solve
    def retarget(self, clip: HOIInput) -> HOIResult:
        self._setup()
        t0 = time.perf_counter()
        body = self._loco.retarget(clip.body)
        body_wall = time.perf_counter() - t0
        timing: dict[str, float] = {"body_solve_s": float(body.timing["batch_solve_s"]),
                                    "body_compile_s": float(body.timing["batch_compile_s"]),
                                    "body_wall_s": body_wall}
        theta: dict[str, np.ndarray] = {}
        floating: dict[str, np.ndarray] = {}
        diag: dict[str, Any] = {}
        presets = {side: self.preset(clip, side) for side in SIDES}
        couple = self.config["couple"]
        pair = (self.floating.solve_pair(clip, presets["right"], couple=couple)
                if couple and presets["right"] == presets["left"] and presets["right"] in ("surface", "keypoints")
                else None)
        for side in SIDES:
            fh = pair[side] if pair is not None else self.floating.solve(clip, side, presets[side])
            theta[side] = fh.fingers
            floating[side] = fh.q
            timing[f"{side}_hand_solve_s"] = fh.solve_s
            timing[f"{side}_hand_compile_s"] = float(fh.timing.get("compile_s", 0.0))
            diag[f"{side}_hand_feasible_frames"] = fh.diagnostics.get("feasible_frames")
            diag[f"{side}_hand_preset"] = presets[side]
            for key in ("hand_hand_max_mm", "hand_hand_max_mm_independent", "coupled"):
                if key in fh.diagnostics:
                    diag[f"{side}_{key}"] = fh.diagnostics[key]
            diag[f"{side}_floating_wrist"] = "dropped (fingers copied onto the body's wrist)"
        # assembly: [base, 29 body joints, right hand, left hand] in the robot's joint order
        names = list(self.robot_cfg.joint_names)
        T = clip.num_frames
        q = np.zeros((T, 7 + len(names)))
        q[:, :7] = body.q[:, :7]
        body_names = list(body.joint_names)
        for k, n in enumerate(body_names):
            q[:, 7 + names.index(n)] = body.q[:, 7 + k]
        hand_names = list(self.floating.hand.joint_names)
        for side in SIDES:
            for k, n in enumerate(hand_names):  # the robot's hand joints are the hand's, renamed per side
                q[:, 7 + names.index(self.hoi_cfg.hand_name(n, side))] = theta[side][:, k]
            for n, k, coef in hand_followers(self.floating.hand):  # coupled joints (RP Hand): their law
                q[:, 7 + names.index(self.hoi_cfg.hand_name(n, side))] = follower_value(coef, theta[side][:, k])
        scene = SceneMap.from_clip_params(body.meta["clip_params"])
        solve_s = timing["body_solve_s"] + timing["right_hand_solve_s"] + timing["left_hand_solve_s"]
        timing.update(solve_s=solve_s, frames=float(T), fps=T / solve_s if solve_s > 0 else float("inf"),
                      compile_s=timing["body_compile_s"] + timing["right_hand_compile_s"] + timing["left_hand_compile_s"])
        parts = self.config[parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), clip.articulated)]
        meta = {
            "method": self.name, "scene_map": scene.to_dict(), "body_config": self._loco.config.path,
            "body_robot": self.config["body_robot"], "hand": self.config["hand"],
            "variant": presets["right"] if presets["right"] == presets["left"] else presets,
            "dexterous_mode": "hand_mesh_object_mesh" if parts is not None else "hand_mesh_only",
            "object_parts": None if parts is None else Path(parts).name,
            "clip_params": body.meta["clip_params"],
        }
        return HOIResult(
            robot=self.robot, method=self.name, clip=clip.name, fps=clip.fps, q=q, joint_names=names,
            object_poses=scene.poses(clip.object_poses), object_scale=1.0,
            part_poses=scene.poses(clip.part_poses()), part_names=clip.part_names,
            table_poses=None if clip.table_poses is None else scene.poses(clip.table_poses), table_scale=scene.scale,
            timing=timing, diagnostics=diag, meta=meta,
            extra={f"floating_q_{s}": q_s for s, q_s in floating.items()})


__all__ = ["DEFAULTS", "DecoupledMethod"]
