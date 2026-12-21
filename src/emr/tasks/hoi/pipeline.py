"""The HOI methods: :class:`HOIPipeline` (``hand_first``), :class:`HOIFastPipeline` (``hand_first_fast``),
:class:`TwoStagePipeline` (``two_stage``, alias ``arch_b``) and :class:`DecoupledMethod` (``decoupled``, the
baseline).

``hand_first`` and ``two_stage`` share one cascade: the scene map (uniform leg scale, floor drop from the rest ankle
height) and the real-size object placed on its support; the hand stage (:mod:`~emr.tasks.hoi.
hand_stage`) plans both hands against the object, deciding contact in the object frame; the body solve
(:mod:`~emr.tasks.hoi.body_solver`) makes the whole body follow the planned palms with the held
object riding on them; the fingers are refit where the achieved palm misses its target. ``hand_first`` runs the
floating-hand solve and its own defaults (:class:`~emr.tasks.hoi.config.HOIConfig`, mapped onto
the body solver's settings), ``two_stage`` the keyframed hand stage
(:class:`~emr.tasks.hoi.config.TwoStageConfig`). ``decoupled`` retargets the body with the
locomotion task and each hand with the dexterous task, and copies the fingers onto the body's wrists."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from emr.robots.hoi_robot import HOIRobotConfig, follower_value, hand_followers, robot_pack
from emr.solvers.block_programs import map_count, map_limit
from emr.tasks.hoi.config import (
    DEFAULTS,
    TWO_STAGE_DEFAULTS,
    TWO_STAGE_TO_HAND_FIRST,
    ArchBConfig,
    HOIConfig,
    TwoStageConfig,
    check_finger_mode,
    foot_links,
    load_body_config,
)
from emr.tasks.hoi.hand_stage import (
    KEYPOINTS_PRESETS,
    PARTS_SETTINGS,
    FloatingHandSolver,
    HandStage,
    parts_setting,
)
from emr.tasks.hoi.object_model import (
    contact_blend,
    human_leg,
    moved,
    place_object,
    smooth_off_contact,
)
from emr.tasks.hoi.types import SIDES, HOIInput, HOIResult, SceneMap, floating_q, mirror_pose

FULL_TARGET = 0.999
_HF_TO_TS = {
    **{hf: ts for ts, hf in TWO_STAGE_TO_HAND_FIRST.items()},
    "smooth_elbow_hold_iters": "refine_elbow_hold_iters",
}
_HF_BODY_KEYS = (
    "stance_lock_frames",
    "stance_lock_settle",
    "stance_ramp_frames",
    "smooth_w_limit_deg",
    "rest_ramp",
    "rest_ramp_frames",
    "projection_median",
)
DEC_DEFAULTS: dict[str, Any] = {
    "body_robot": "unitree_g1",
    "hand": "sharpa_wave",
    "variant": "surface",
    "variant_without_parts": "fast",
    "couple": "auto",
    "object_parts": None,
    "object_parts_arctic": None,
    "object_parts_humoto": None,
    "object_max_planes": 32,
    "delta_max_mm_with_parts": 4.5,
}


def plan_targets(plan: Any, part_poses: np.ndarray) -> np.ndarray:
    """``[T, 2, 4, 4]`` the plan's object-relative palms on the robot's parts ``part_poses [T, P, 4, 4]``."""
    idx = np.arange(len(part_poses))
    return np.stack(
        [part_poses[idx, np.asarray(plan.part)[:, k]] @ np.asarray(plan.palm_in_part)[:, k] for k in range(2)], axis=1
    )


def pose_errors(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position (mm) and rotation (deg) differences of poses ``A`` and ``B`` ``[..., 4, 4]``."""
    ra, rb = A[..., :3, :3], B[..., :3, :3]
    rot_deg = np.degrees(
        2.0 * np.arcsin(np.minimum(1.0, np.linalg.norm(ra - rb, axis=(-2, -1)) / (2.0 * np.sqrt(2.0))))
    )
    return 1e3 * np.linalg.norm(A[..., :3, 3] - B[..., :3, 3], axis=-1), rot_deg


def refit_fingers(plan: np.ndarray, refit: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """``[T, 2, F]`` the plan's fingers plus the refit's change on the frames ``mask [T, 2]``, smoothed by a Gaussian of
    ``sigma`` frames (zero off the mask): each refit frame is solved on its own, so its change is noisy from frame to
    frame and steps where the mask starts and ends."""
    from scipy.ndimage import gaussian_filter1d

    d = np.where(np.asarray(mask, bool)[..., None], np.asarray(refit) - plan, 0.0)
    return plan + (gaussian_filter1d(d, float(sigma), axis=0, mode="constant") if sigma > 0 else d)


def merge_q(
    q_body: np.ndarray,
    body_names: list[str],
    fingers: np.ndarray,
    hand_names: list[str],
    joint_names: list[str],
    hand_name: Any,
    followers: tuple[tuple[str, int, tuple[float, ...]], ...] = (),
) -> np.ndarray:
    """``[T, 7 + n]`` in ``joint_names`` order: the base and ``body_names`` columns of ``q_body``, then the fingers
    ``[T, 2, F]`` (hand joint order ``hand_names``; ``hand_name(n, side)`` gives the robot joint) and the hand's
    coupled joints (``followers``: :func:`~emr.robots.hoi_robot.hand_followers`). Every joint
    must get a value."""
    q_body, col = np.asarray(q_body, dtype=np.float64), {n: i for i, n in enumerate(joint_names)}
    out, seen = np.zeros((len(q_body), 7 + len(joint_names))), np.zeros(len(joint_names), dtype=bool)
    out[:, :7] = q_body[:, :7]
    for j, n in enumerate(body_names):
        out[:, 7 + col[n]], seen[col[n]] = q_body[:, 7 + j], True
    for k, side in enumerate(SIDES):
        for j, n in enumerate(hand_names):
            c = col[hand_name(n, side)]
            out[:, 7 + c], seen[c] = fingers[:, k, j], True
        for n, j, coef in followers:
            c = col[hand_name(n, side)]
            out[:, 7 + c], seen[c] = follower_value(coef, fingers[:, k, j]), True
    if not seen.all():
        raise ValueError(
            f"two_stage: joints without a value: {[n for n, s in zip(joint_names, seen, strict=True) if not s]}"
        )
    return out


def plan_floating_q(plan: Any, clip: HOIInput, hand_mirror: np.ndarray) -> dict[str, np.ndarray]:
    """Per side ``[T, 6 + F]`` floating-hand configurations of the plan in that hand's scene (the left one mirrored):
    the evaluator's palm-vs-floating reference (``extra_floating_q_<side>``)."""
    palms = plan_targets(plan, clip.part_poses())
    return {
        side: floating_q(
            mirror_pose(palms[:, k], hand_mirror) if side == "left" else palms[:, k], np.asarray(plan.fingers)[:, k]
        )
        for k, side in enumerate(SIDES)
    }


class _HOILocoView:
    def __init__(self, loco: Any, q_min: np.ndarray, q_max: np.ndarray) -> None:
        self._loco = loco
        self.q_min = q_min
        self.q_max = q_max

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loco, name)


class _HOIBodyView:
    def __init__(self, solver: Any, q_min: np.ndarray, q_max: np.ndarray, finger_mode: str) -> None:
        self._solver = solver
        self.loco = _HOILocoView(solver.loco, q_min, q_max)
        self.foot_links = foot_links(solver.model.config)
        self.finger_mode = finger_mode

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)


def _meta(
    name: str,
    cfg: dict[str, Any],
    clip: HOIInput,
    scene: SceneMap,
    params: dict[str, Any],
    body_config: str,
    **extra: Any,
) -> dict[str, Any]:
    parts = cfg[parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), clip.articulated)]
    return {
        "method": name,
        "scene_map": scene.to_dict(),
        **extra,
        "body_config": body_config,
        "hand": cfg["hand"],
        **({"preset": cfg["preset"]} if "preset" in cfg else {}),
        "dexterous_mode": "hand_mesh_object_mesh" if parts is not None else "hand_mesh_only",
        "object_parts": None if parts is None else Path(parts).name,
        "clip_params": params,
    }


def _with_fps(timing: dict[str, float], T: int, solve_s: float, compile_s: float) -> dict[str, float]:
    timing.update(
        solve_s=solve_s, frames=float(T), fps=T / solve_s if solve_s > 0 else float("inf"), compile_s=compile_s
    )
    return timing


class _BaseHOIPipeline:
    name, _config_cls = "", HOIConfig

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: Any = None) -> None:
        self.robot = robot
        self.settings = self._settings(config.to_dict() if isinstance(config, self._config_cls) else config, robot)
        self.config, self._ready = self.settings.to_dict(), False

    def _settings(self, overrides: dict[str, Any] | None, robot: str) -> Any:
        return self._config_cls.from_dict(overrides, robot=robot)

    def _result(
        self,
        clip: HOIInput,
        scene: SceneMap,
        params: Any,
        delta: np.ndarray,
        plan: Any,
        body: Any,
        q: np.ndarray,
        fq: dict[str, np.ndarray],
        timing: dict[str, float],
        diag: dict[str, Any],
        **meta_extra: Any,
    ) -> HOIResult:
        meta = {
            **_meta(self.name, self.config, clip, scene, params.to_dict(), self.loco_cfg.path, **meta_extra),
            "settings": {k: v for k, v in self.config.items() if k not in PARTS_SETTINGS},
        }
        objects = np.asarray(body.object_poses, dtype=np.float64)
        extra = {
            **{f"floating_q_{s}": fq[s] for s in SIDES},
            "object_offset": delta,
            "palm_target": np.asarray(body.palm_target),
            "palm_blend": np.asarray(plan.blend),
            "palm_achieved": np.asarray(body.achieved_palm),
        }
        return HOIResult(
            robot=self.robot,
            method=self.name,
            clip=clip.name,
            fps=clip.fps,
            q=q,
            joint_names=list(self.joint_names),
            object_poses=objects[:, 0],
            object_scale=1.0,
            part_poses=objects,
            part_names=clip.part_names,
            table_poses=None if clip.table_poses is None else scene.poses(clip.table_poses),
            table_scale=scene.scale,
            timing=timing,
            diagnostics=diag,
            meta=meta,
            extra=extra,
        )

    def _merge(self, body: Any, fingers: np.ndarray) -> np.ndarray:
        return merge_q(
            body.q_body,
            list(body.joint_names),
            np.clip(fingers, *self.finger_limits),
            self.hand_joint_names,
            self.joint_names,
            self.hoi_cfg.hand_name,
            self.followers,
        )

    def _init_common(self, body_cfg: dict[str, Any], hand_cfg: dict[str, Any]) -> None:
        from emr.tasks.hoi.body_solver import BodySolver
        from emr.tasks.locomotion.engine import chain_length

        pack = robot_pack(self.robot)
        self.hoi_cfg = pack.cfg
        self.joint_names = list(pack.full_joint_names)
        self.loco_cfg = load_body_config(body_cfg["body_config"])
        self.hands, self._solver = HandStage(self.robot, hand_cfg), BodySolver(self.robot, body_cfg)
        tfs0 = self._solver.model.zero_pose_transforms()
        self.robot_leg = float(
            np.mean(
                [
                    chain_length([self._solver.model.link_position(p, tfs0) for p in ch])
                    for ch in self.loco_cfg.scaling.leg.robot
                ]
            )
        )
        self.ankle_height, self.hand_joint_names = (
            float(self._solver.model.config.ankle_height),
            list(self.hands.joint_names),
        )
        self.full_q_min, self.full_q_max = pack.full_q_min.copy(), pack.full_q_max.copy()
        nb = len(self._solver.joint_names)
        self.full_q_min[:nb], self.full_q_max[:nb] = self._solver.loco.q_min, self._solver.loco.q_max
        cols = [[self.joint_names.index(self.hoi_cfg.hand_name(n, s)) for n in self.hand_joint_names] for s in SIDES]
        lo, hi = self.full_q_min[cols].copy(), self.full_q_max[cols].copy()
        hand = self.hands._sphere_data()["hand"]
        self.followers = hand_followers(hand)
        for j in sorted({j for _, j, _ in self.followers}):
            lo[:, j], hi[:, j] = (
                np.maximum(lo[:, j], float(hand.q_lower[j])),
                np.minimum(hi[:, j], float(hand.q_upper[j])),
            )
        self.finger_limits = (lo, hi)

    def scene_map(self, clip: HOIInput) -> tuple[SceneMap, Any]:
        from emr.tasks.locomotion.engine import ClipParams

        body = clip.body
        s = self.robot_leg / human_leg(body)
        ankle = float(np.mean([body.rest_height(a) for a in self.loco_cfg.floor.human_ankles]))
        dz = s * (ankle + body.floor_z) - self.ankle_height
        return SceneMap(s, (0.0, 0.0, -dz)), ClipParams(s, s, dz, None, None, ankle)

    def _release_hand_programs(self) -> None:
        from emr.prep import fast_prep
        from emr.solvers.jax_setup import trim_heap

        near_limit = (maps := map_count()) is not None and maps > max((map_limit() or 65_530) - 8_000, 8_000)
        if not fast_prep() or near_limit:
            self.hands.release_programs()
            gc.collect()
            trim_heap()

    def refit_mask(
        self, plan: Any, achieved: np.ndarray, part_poses: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, ang = pose_errors(achieved, plan_targets(plan, part_poses))
        full = np.asarray(plan.blend) >= FULL_TARGET
        return (
            full
            & (
                (pos > float(self.config.get("refit_mm", TWO_STAGE_DEFAULTS["refit_mm"])))
                | (ang > float(self.config.get("refit_deg", TWO_STAGE_DEFAULTS["refit_deg"])))
            ),
            pos,
            ang,
        )

    def _refit(self, clip: HOIInput, plan: Any, body: Any) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
        fingers = np.asarray(plan.fingers, dtype=np.float64)
        mask, pos, ang = self.refit_mask(plan, body.achieved_palm, body.object_poses)
        full = np.asarray(plan.blend) >= FULL_TARGET
        diag = {
            **{
                f"{s}_palm_miss_mm_mean": (float(pos[full[:, k], k].mean()) if full[:, k].any() else None)
                for k, s in enumerate(SIDES)
            },
            **{
                f"{s}_palm_miss_deg_mean": (float(ang[full[:, k], k].mean()) if full[:, k].any() else None)
                for k, s in enumerate(SIDES)
            },
            **{f"{s}_refit_frames": int(mask[:, k].sum()) for k, s in enumerate(SIDES)},
        }
        if not (on := bool(self.config.get("refit", True))) or not mask.any():
            return fingers, {"solve_s": 0.0, "compile_s": 0.0}, {**diag, "refit": "off" if not on else "no misses"}
        from emr.prep import fast_prep

        if not fast_prep():
            self._solver.release_programs()
        out = self.hands.refit(clip, plan, body.achieved_palm, mask, part_poses=body.object_poses)
        t0 = time.perf_counter()
        fingers = refit_fingers(
            fingers, out, mask, float(self.config.get("refit_sigma_frames", TWO_STAGE_DEFAULTS["refit_sigma_frames"]))
        )
        rt = self.hands.last_refit
        if not fast_prep():
            self._release_hand_programs()
        return (
            fingers,
            {"solve_s": rt["solve_s"] + time.perf_counter() - t0, "compile_s": rt["compile_s"]},
            {**diag, "refit": "applied"},
        )


class TwoStagePipeline(_BaseHOIPipeline):
    """The two-stage HOI solver (module docstring). ``config`` overrides
    :class:`~emr.tasks.hoi.config.TwoStageConfig`."""

    name, _config_cls = "two_stage", TwoStageConfig

    def _setup(self) -> None:
        if not self._ready:
            self._init_common(self.config, self.config)
            self.body, self._ready = self._solver, True

    def retarget(self, clip: HOIInput) -> HOIResult:
        """Retarget one clip: scene map, hand stage, body solve, finger refit."""
        from emr.tasks.hoi import two_stage as ts_mod

        self._setup()
        timing = {}
        diag = {}
        t0 = time.perf_counter()
        scene, params = self.scene_map(clip)
        delta = ts_mod.place_object(clip, scene)
        placed = moved(clip.part_poses(), delta)
        timing["scene_solve_s"], plan = time.perf_counter() - t0, self.hands.solve(clip, scene)
        timing.update(hand_solve_s=float(plan.solve_s), hand_compile_s=float(plan.diagnostics.get("compile_s", 0.0)))
        diag.update({f"hand_{k}": v for k, v in plan.diagnostics.items() if k != "compile_s"})
        self._release_hand_programs()
        body = self.body.solve(clip, scene, params, plan, placed)
        bt = dict(body.timing)
        timing.update(
            body_solve_s=float(bt.pop("solve_s")),
            body_compile_s=float(bt.pop("compile_s", 0.0)),
            **{f"body_{k}": float(v) for k, v in bt.items()},
        )
        diag.update({f"body_{k}": v for k, v in body.diagnostics.items()})
        fingers, rt, rd = self._refit(clip, plan, body)
        timing.update(refit_solve_s=rt["solve_s"], refit_compile_s=rt["compile_s"])
        diag.update(rd)
        _with_fps(
            timing,
            clip.num_frames,
            timing["scene_solve_s"] + timing["hand_solve_s"] + timing["body_solve_s"] + timing["refit_solve_s"],
            timing["hand_compile_s"] + timing["body_compile_s"] + timing["refit_compile_s"],
        )
        from emr.solvers.jax_setup import trim_heap

        out = self._result(
            clip,
            scene,
            params,
            delta,
            plan,
            body,
            self._merge(body, fingers),
            ts_mod.plan_floating_q(plan, clip, self.hoi_cfg.hand_mirror),
            timing,
            diag,
        )
        gc.collect()
        trim_heap()
        return out


class HOIPipeline(_BaseHOIPipeline):
    """The ``hand_first`` HOI method (module docstring). ``config`` overrides :class:`HOIConfig` / :data:`DEFAULTS`."""

    name, _is_fast = "hand_first", False

    def _body_and_hand_cfg(self) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = self.config
        base = (
            HOIConfig.fast(robot=self.robot) if self._is_fast else HOIConfig.from_dict(None, robot=self.robot)
        ).to_dict()
        hand_cfg: dict[str, Any] = {**cfg, "wrist_rows": False}
        keep = (
            "hand",
            "body_config",
            "palm_rot_weight",
            "feedback",
            "rest_speed_mps",
            "head_relation",
            "head_near_m",
            "head_far_m",
            "head_max_offset_m",
            "head_clearance_m",
            *_HF_BODY_KEYS,
            *PARTS_SETTINGS,
        )
        body_cfg: dict[str, Any] = {**TWO_STAGE_DEFAULTS, **{k: cfg[k] for k in keep}, "refine_w_palm_deg": 4.0}
        if self._is_fast:
            hand_cfg.update(hold_keyframe_stride=6, free_keyframe_stride=4)
            body_cfg.update(
                sweep_steps=1,
                refine_iters=2,
                track_steps=1,
                head_robot_hull_points=cfg["head_robot_hull_points"],
                refine_acc_cap=0.0,
                refine_pelvis_acc_cap=0.0,
            )
        for k, v in cfg.items():
            if v != base.get(k):
                if k in _HF_TO_TS:
                    body_cfg[_HF_TO_TS[k]] = v
                elif k in body_cfg or k in DEFAULTS:
                    body_cfg[k] = v
        if not cfg["smooth"]:
            body_cfg.update(refine_iters=0, projection=False)
        return body_cfg, hand_cfg

    def _setup(self) -> None:
        if self._ready:
            return
        check_finger_mode(self.config["finger_mode"])
        if self.config["feedback"] not in ("shift", "none"):
            raise ValueError(f"hand_first feedback {self.config['feedback']!r}: 'shift' or 'none'")
        self._init_common(*self._body_and_hand_cfg())
        self._floating, self._hand, self._head = self.hands.solver, self.hands._sphere_data()["hand"], self._solver.head
        self._last_floating: dict[str, Any] = {}
        self.body, self._ready = (
            _HOIBodyView(self._solver, self.full_q_min, self.full_q_max, self.config["finger_mode"]),
            True,
        )

    def floating_hands(self, clip: HOIInput) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, Any]]:
        """Floating-hand solutions ``[T, 6 + n]`` per side (in that hand's scene), timing and diagnostics, from
        :class:`~emr.tasks.hoi.hand_stage.FloatingHandSolver`."""
        q = {}
        timing = {}
        diag = {}
        self._last_floating = {}
        pair = self._floating.solve_pair(clip, self.config["preset"], couple="auto")
        for side in SIDES:
            self._last_floating[side] = fh = pair[side]
            for key in ("hand_hand_max_mm", "hand_hand_max_mm_independent"):
                if key in fh.diagnostics:
                    diag[f"{side}_{key}"] = fh.diagnostics[key]
            q[side] = np.asarray(fh.q, dtype=np.float64)
            timing[f"{side}_hand_solve_s"] = float(fh.solve_s)
            timing[f"{side}_hand_compile_s"] = float(fh.timing.get("compile_s", 0.0))
            diag[f"{side}_hand_feasible_frames"] = fh.diagnostics.get("feasible_frames")
        return q, timing, diag

    def retarget(self, clip: HOIInput, floating: dict[str, np.ndarray] | None = None) -> HOIResult:
        """Retarget one clip. ``floating``: precomputed floating-hand solutions (tests, ablations); their time is then
        not counted."""
        self._setup()
        cfg = self.config
        timing = {}
        diag = {}
        t0 = time.perf_counter()
        scene, params = self.scene_map(clip)
        delta = place_object(clip, scene)
        placed = moved(clip.part_poses(), delta)
        timing["scene_solve_s"], floating_given = time.perf_counter() - t0, (floating is not None)
        has_parts = self.hands.solver.parts_dir(clip, "right") is not None
        custom_fh = (
            "floating_hands" in self.__dict__
            or getattr(type(self), "floating_hands", None) is not HOIPipeline.floating_hands
        )
        if floating_given:
            plan = self.hands.plan_from_floating(clip, scene, floating)
            timing.update(
                right_hand_solve_s=0.0, left_hand_solve_s=0.0, right_hand_compile_s=0.0, left_hand_compile_s=0.0
            )
            diag["floating"] = "given"
        elif custom_fh or not has_parts or cfg["preset"] not in KEYPOINTS_PRESETS:
            floating, t2, d2 = self.floating_hands(clip)
            t_p, plan = time.perf_counter(), self.hands.plan_from_floating(clip, scene, floating)
            timing.update(t2)
            timing["right_hand_solve_s"] = timing.get("right_hand_solve_s", 0.0) + (time.perf_counter() - t_p)
            diag.update(d2)
            self._release_hand_programs()
        else:
            plan = self.hands.solve(clip, scene)
            pd = plan.diagnostics
            left_s = float(pd.get("left_solve_s", 0.0) + pd.get("left_plan_s", 0.0))
            timing.update(
                right_hand_solve_s=max(0.0, float(plan.solve_s) - left_s),
                left_hand_solve_s=left_s,
                right_hand_compile_s=float(pd.get("compile_s", 0.0)),
                left_hand_compile_s=0.0,
            )
            diag.update({f"hand_{k}": v for k, v in pd.items() if k != "compile_s"})
            self._release_hand_programs()
        body = self._solver.solve(clip, scene, params, plan, placed)
        bt = dict(body.timing)
        body_total = float(bt.pop("solve_s"))
        timing["body_prep_s"], timing["feedback_solve_s"] = float(bt.get("prep_s", 0.0)), float(bt.get("object_s", 0.0))
        timing["body_solve_s"], timing["body_compile_s"] = (
            max(0.0, body_total - timing["body_prep_s"] - timing["feedback_solve_s"]),
            float(bt.pop("compile_s", 0.0)),
        )
        diag.update({f"body_{k}": v for k, v in body.diagnostics.items()})
        if not floating_given and has_parts and cfg["preset"] in KEYPOINTS_PRESETS:
            fingers, rt, rd = self._refit(clip, plan, body)
            timing["body_solve_s"] += rt["solve_s"]
            timing["body_compile_s"] += rt["compile_s"]
            diag.update(rd)
        else:
            fingers = np.asarray(plan.fingers, dtype=np.float64)
        q = self._merge(body, fingers)
        q[:, 7:] = np.clip(q[:, 7:], self.full_q_min, self.full_q_max)
        idx, final_parts = np.arange(clip.num_frames), np.asarray(body.object_poses, dtype=np.float64)
        for k, side in enumerate(SIDES):
            m = np.asarray(clip.contact_frames[side], dtype=bool)
            if not floating_given and m.any():
                pk, pip = np.asarray(plan.part)[:, k], np.asarray(plan.palm_in_part)[:, k]
                for tag, Pp in (("body", placed), ("final", final_parts)):
                    pe, re = pose_errors(np.linalg.inv(Pp[idx, pk]) @ body.achieved_palm[:, k], pip)
                    diag.update(
                        {
                            f"{side}_palm_vs_floating_{tag}_mm_mean": float(pe[m].mean()),
                            f"{side}_palm_vs_floating_{tag}_mm_max": float(pe[m].max()),
                            f"{side}_palm_vs_floating_{tag}_deg_mean": float(re[m].mean()),
                            f"{side}_palm_vs_floating_{tag}_deg_max": float(re[m].max()),
                        }
                    )
            err, ang = pose_errors(body.achieved_palm[:, k], body.palm_target[:, k])
            diag.update(
                {
                    f"{side}_palm_err_mm_contact_p50": float(np.median(err[m])) if m.any() else None,
                    f"{side}_palm_err_mm_contact_max": float(err[m].max()) if m.any() else None,
                    f"{side}_palm_err_mm_all_p50": float(np.median(err)),
                    f"{side}_palm_err_deg_contact_p50": float(np.median(ang[m])) if m.any() else None,
                    f"{side}_palm_err_deg_contact_max": float(ang[m].max()) if m.any() else None,
                }
            )
        _with_fps(
            timing,
            clip.num_frames,
            timing["scene_solve_s"]
            + timing["right_hand_solve_s"]
            + timing["left_hand_solve_s"]
            + timing["body_prep_s"]
            + timing["body_solve_s"]
            + timing["feedback_solve_s"],
            timing["body_compile_s"] + timing.get("right_hand_compile_s", 0.0) + timing.get("left_hand_compile_s", 0.0),
        )
        fq = floating if floating is not None else plan_floating_q(plan, clip, self.hoi_cfg.hand_mirror)
        from emr.solvers.jax_setup import trim_heap

        out = self._result(
            clip,
            scene,
            params,
            delta,
            plan,
            body,
            q,
            fq,
            timing,
            diag,
            object_placement="lowest point and horizontal centre mapped by the scene map; real size; human orientation",
        )
        gc.collect()
        trim_heap()
        return out


class HOIFastPipeline(HOIPipeline):
    """The ``hand_first_fast`` preset of the ``hand_first`` method (:meth:`HOIConfig.fast`)."""

    name, _is_fast = "hand_first_fast", True

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: Any = None) -> None:
        self._given = isinstance(config, HOIConfig)
        super().__init__(robot, config)

    def _settings(self, overrides: dict[str, Any] | None, robot: str) -> Any:
        return HOIConfig.from_dict(overrides, robot=robot) if self._given else HOIConfig.fast(overrides, robot=robot)


class DecoupledMethod:
    """The ``decoupled`` baseline (module docstring): locomotion body, dexterous hands, fingers copied onto the body's
    wrists. ``config`` overrides :data:`DEC_DEFAULTS`."""

    name = "decoupled"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | None = None) -> None:
        self.robot, hoi = robot, HOIRobotConfig.load(robot)
        self.config = {**DEC_DEFAULTS, "body_robot": hoi.body, "hand": hoi.hand, **(config or {})}
        self._loco = self._floating = None

    def _setup(self) -> None:
        if self._loco is not None:
            return
        from emr.robots.humanoid import HumanoidConfig
        from emr.tasks.locomotion import LocomotionRetargeter

        cfg = self.config
        self.hoi_cfg, self.pack = HOIRobotConfig.load(self.robot), robot_pack(self.robot)
        self._loco = LocomotionRetargeter(
            cfg["body_robot"],
            load_body_config(f"smplx_to_{HumanoidConfig.load(cfg['body_robot']).name}"),
            human_model="smplx",
            self_collision=False,
        )
        self._floating = FloatingHandSolver(
            cfg["hand"],
            object_parts=cfg["object_parts"],
            object_parts_arctic=cfg["object_parts_arctic"],
            object_parts_humoto=cfg["object_parts_humoto"],
            max_planes=int(cfg["object_max_planes"]),
            delta_max_mm_with_parts=float(cfg["delta_max_mm_with_parts"]),
            robot=self.robot,
        )

    @property
    def floating(self) -> Any:
        """The :class:`~emr.tasks.hoi.hand_stage.FloatingHandSolver` of the hands."""
        self._setup()
        return self._floating

    def preset(self, clip: HOIInput, side: str) -> str:
        """The floating-hand preset of a hand: ``variant`` with the clip's object parts, else
        ``variant_without_parts``."""
        return self.config["variant" if self.floating.parts_dir(clip, side) is not None else "variant_without_parts"]

    def retarget(self, clip: HOIInput) -> HOIResult:
        """Retarget one clip: the body with the locomotion task, each hand with the dexterous task (coupled when both
        use the same preset)."""
        self._setup()
        t0, body = time.perf_counter(), self._loco.retarget(clip.body)
        timing: dict[str, float] = {
            "body_solve_s": float(body.timing["batch_solve_s"]),
            "body_compile_s": float(body.timing["batch_compile_s"]),
            "body_wall_s": time.perf_counter() - t0,
        }
        theta = {}
        floating = {}
        diag = {}
        presets = {side: self.preset(clip, side) for side in SIDES}
        couple = self.config["couple"]
        pair = (
            self.floating.solve_pair(clip, presets["right"], couple=couple)
            if couple and presets["right"] == presets["left"] and presets["right"] in ("surface", "keypoints")
            else None
        )
        for side in SIDES:
            fh = pair[side] if pair is not None else self.floating.solve(clip, side, presets[side])
            theta[side], floating[side] = fh.fingers, fh.q
            timing[f"{side}_hand_solve_s"] = fh.solve_s
            timing[f"{side}_hand_compile_s"] = float(fh.timing.get("compile_s", 0.0))
            diag[f"{side}_hand_feasible_frames"] = fh.diagnostics.get("feasible_frames")
            diag[f"{side}_hand_preset"] = presets[side]
            for key in ("hand_hand_max_mm", "hand_hand_max_mm_independent", "coupled"):
                if key in fh.diagnostics:
                    diag[f"{side}_{key}"] = fh.diagnostics[key]
            diag[f"{side}_floating_wrist"] = "dropped (fingers copied onto the body's wrist)"
        names = list(self.pack.full_joint_names)
        q = merge_q(
            body.q,
            list(body.joint_names),
            np.stack([theta[s] for s in SIDES], axis=1),
            list(self.floating.hand.joint_names),
            names,
            self.hoi_cfg.hand_name,
            hand_followers(self.floating.hand),
        )
        scene = SceneMap.from_clip_params(body.meta["clip_params"])
        _with_fps(
            timing,
            clip.num_frames,
            timing["body_solve_s"] + timing["right_hand_solve_s"] + timing["left_hand_solve_s"],
            timing["body_compile_s"] + timing["right_hand_compile_s"] + timing["left_hand_compile_s"],
        )
        meta = _meta(
            self.name,
            self.config,
            clip,
            scene,
            body.meta["clip_params"],
            self._loco.config.path,
            body_robot=self.config["body_robot"],
            variant=presets["right"] if presets["right"] == presets["left"] else presets,
        )
        return HOIResult(
            robot=self.robot,
            method=self.name,
            clip=clip.name,
            fps=clip.fps,
            q=q,
            joint_names=names,
            object_poses=scene.poses(clip.object_poses),
            object_scale=1.0,
            part_poses=scene.poses(clip.part_poses()),
            part_names=clip.part_names,
            table_poses=None if clip.table_poses is None else scene.poses(clip.table_poses),
            table_scale=scene.scale,
            timing=timing,
            diagnostics=diag,
            meta=meta,
            extra={f"floating_q_{s}": q_s for s, q_s in floating.items()},
        )


ArchBPipeline = TwoStagePipeline

__all__ = [
    "ArchBConfig",
    "ArchBPipeline",
    "DEC_DEFAULTS",
    "DEFAULTS",
    "DecoupledMethod",
    "HOIConfig",
    "HOIFastPipeline",
    "HOIPipeline",
    "TwoStageConfig",
    "TwoStagePipeline",
    "contact_blend",
    "merge_q",
    "place_object",
    "plan_floating_q",
    "plan_targets",
    "pose_errors",
    "refit_fingers",
    "smooth_off_contact",
]
