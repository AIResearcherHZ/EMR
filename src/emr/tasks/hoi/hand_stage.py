"""HOI hand stage: both robot hands planned before the body, and the floating-hand solver.

:class:`FloatingHandSolver` solves one floating robot hand per side on an HOI clip with the dexterous task's methods (a
frax preset, or ``"keypoints"``: Keypoints + Object mesh). :class:`HandStage` runs the Keypoints + Object mesh solve on
keyframes (where the hand's keypoints leave the straight line between solved frames) and assembles the :class:`HandPlan`
the body tracks: the fingers, the palm in its contacted part's frame, the free-hand palm and the blend between the two,
and the hand's collision spheres. A hand with no contact and a palm blend of 0 on every frame (idle) keeps the free-hand
prior's palm and has its fingers solved on it; with the ``keypoints_fast`` preset it keeps the prior and has no solve
(``idle_bypass``)."""

from __future__ import annotations

import dataclasses
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from emr.datasets.grab import MIRROR_X
from emr.tasks.dexterous.interaction_mesh import (
    FINGERTIPS,
    KEYPOINT_MAPS,
    _euler_xyz_to_matrix,
    _matrix_to_rotvec,
    unwrap_rotvec,
)
from emr.tasks.hoi.object_model import (
    contact_blend,
    distance_blend,
    hand_object_distance,
    smooth_off_contact,
    smooth_poses,
    vertex_tree,
)
from emr.tasks.hoi.types import SIDES, mirror_pose, palm_from_floating

FAR = 0
NEAR = 1
HELD = 2
KEYPOINTS_PRESET, KEYPOINTS_FAST_PRESET = "keypoints", "keypoints_fast"
KEYPOINTS_PRESETS = (KEYPOINTS_PRESET, KEYPOINTS_FAST_PRESET)
PRESETS = ("surface", "fast", KEYPOINTS_PRESET, KEYPOINTS_FAST_PRESET)
PARTS_SETTINGS = ("object_parts", "object_parts_arctic", "object_parts_humoto")
_SPHERE_MEMO: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
_SPHERE_MEMO_MAX = 8

DEFAULTS: dict[str, Any] = {
    "contact_ramp": 10,
    "near_m": 0.05,
    "far_m": 0.25,
    "near_pos_sigma_frames": 3.0,
    "near_rot_sigma_frames": 6.0,
    "free_sigma_frames": 6.0,
    "object_max_planes": 32,
    "delta_max_mm_with_parts": 4.5,
    # a hand that never comes near the object: True keeps the free-hand prior (palm and fingers) without a solve;
    # False keeps the prior's palm and solves the fingers on it, on keyframes every idle_keyframe_stride frames, and
    # keeps them where their thumb-to-fingertip distances are nearer the human's than the prior's (SHARPA Wave and
    # Dex5-1: 16-17 -> 4 mm off; RP Hand's prior is the nearer, 6 mm); a full solve (the palm too) shakes the fingers
    # (idle finger acceleration RMS 2.95 vs 1.05 on G1 hoi_smoke6). None (auto): True for the keypoints_fast preset
    # (hand_first_fast), else False
    "idle_bypass": None,
    "topology_stride": 4,
    "topology_span": 0,
    "topology_disp_tol": 0.015,
    "hold_keyframe_stride": 4,
    "free_keyframe_stride": 2,
    # keyframe stride of an idle hand's finger solve (idle_bypass False): its fingers move slowly and are filtered
    # after; 4 instead of 2 halves the keyframes for at most 0.3 mm more pinch error and a little more finger
    # acceleration (RMS 1.05 -> 1.34 on G1 hoi_smoke6, full solve 2.95)
    "idle_keyframe_stride": 4,
    "keyframe_tol_mm": 2.0,
    "resolve_depth_mm": 0.5,
    "wrist_rows": None,
    "solver": {
        "samples_per_link": 256,
        "cluster_size": 16,
        "clusters_checked": 3,
        "parts_per_link": 4,
        "max_pen_rows": 96,
        "max_self_rows": 16,
        "iters_first": 12,
        "warmup_iters_first": 10,
        "iters": 5,
        "iters_far": 2,
        "iters_smooth": 2,
        "iters_smooth_clean": 2,
        "smooth_disp_tol": 0.012,
        "convergence": 2e-3,
        "qp_tol": 1e-6,
        "qp_ruiz": False,
    },
}


def parts_setting(dataset: str | None, articulated: bool = False) -> str:
    """The method setting that holds the convex-parts folder of a clip's object: ``object_parts`` (GRAB),
    ``object_parts_arctic`` (ARCTIC, one folder per body) or ``object_parts_humoto`` (HUMOTO). Every dataset has its
    own folder, as the datasets share object names."""
    if dataset == "humoto":
        return "object_parts_humoto"
    if dataset not in (None, "grab", "arctic"):
        raise ValueError(f"no convex-parts setting for dataset {dataset!r} (known: grab, arctic, humoto)")
    return "object_parts_arctic" if articulated or dataset == "arctic" else "object_parts"


def contacted_part(clip: Any, side: str, palm_pos: np.ndarray) -> np.ndarray:
    """``[T]`` index of the object part a hand touches: per frame the part most of its active contact anchors are
    nearest to (world frame); frames without anchors: the part nearest to ``palm_pos [T, 3]``. A rigid object: all 0."""
    T, parts = len(palm_pos), clip.parts
    if (n_parts := len(parts)) == 1:
        return np.zeros(T, dtype=np.int64)
    trees, poses = [vertex_tree(p) for p in parts], [np.asarray(p.poses, np.float64) for p in parts]
    ca = (clip.contacts or {}).get(side)
    c, act = (None, None) if ca is None else (np.asarray(ca.c, np.float64), np.asarray(ca.active, bool))
    has_act, out = np.zeros(T, dtype=bool), np.zeros(T, dtype=np.int64)
    if act is not None and len(act):
        has_act[: min(T, len(act))] = act[: min(T, len(act))].any(axis=1)
    if len(no_act := np.flatnonzero(~has_act)):
        out[no_act] = np.argmin(
            np.stack(
                [
                    tr.query(np.einsum("ni,nij->nj", palm_pos[no_act] - P[no_act, :3, 3], P[no_act, :3, :3]))[0]
                    for tr, P in zip(trees, poses, strict=True)
                ]
            ),
            axis=0,
        )
    if has_act.any() and c is not None and act is not None:
        t_idx, a_idx = np.nonzero(act[: min(T, len(act))])
        d_act = np.stack(
            [
                tr.query(np.einsum("ni,nij->nj", c[t_idx, a_idx] - P[t_idx, :3, 3], P[t_idx, :3, :3]))[0]
                for tr, P in zip(trees, poses, strict=True)
            ]
        )
        counts, act_frames = np.zeros((T, n_parts), dtype=np.int64), np.flatnonzero(has_act)
        np.add.at(counts, (t_idx, np.argmin(d_act, axis=0)), 1)
        out[act_frames] = np.argmax(counts[act_frames], axis=1)
    return out


@dataclass
class FloatingHand:
    """One hand's floating solve on an HOI clip: ``side``, ``preset``, ``q [T, 6 + n]`` (palm translation, axis-angle,
    joints in that hand's own scene, mirrored for the left), ``joint_names``, ``fingers [T, n]``, solve time, timing
    and diagnostics."""

    side: str
    preset: str
    q: np.ndarray
    joint_names: list[str]
    fingers: np.ndarray
    palm_world: np.ndarray
    part_index: np.ndarray
    palm_in_part: np.ndarray
    solve_s: float
    fps: float
    timing: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class FloatingHandSolver:
    """The floating-hand solve of a robot ``hand`` on HOI clips (see the module docstring). ``object_parts`` /
    ``object_parts_arctic`` / ``object_parts_humoto``: folders of convex decompositions of the GRAB, ARCTIC and
    HUMOTO objects, chosen per clip by :func:`parts_setting`."""

    def __init__(
        self,
        hand: str = "sharpa_wave",
        *,
        object_parts: Any = None,
        object_parts_arctic: Any = None,
        object_parts_humoto: Any = None,
        max_planes: int = 32,
        delta_max_mm_with_parts: float | None = 4.5,
        release: bool = True,
        pair_margin_mm: float = 2.0,
        pair_delta_mm: float = 2.0,
        couple_above_mm: float = 5.0,
        robot: str = "unitree_g1_sharpa_wave",
    ) -> None:
        self.hand_name, self.robot = hand, robot
        self.object_parts = object_parts
        self.object_parts_arctic = object_parts_arctic
        self.object_parts_humoto = object_parts_humoto
        self.max_planes = int(max_planes)
        self.delta_max_mm_with_parts = delta_max_mm_with_parts
        self.release = bool(release)
        self.pair_margin_mm = float(pair_margin_mm)
        self.pair_delta_mm = float(pair_delta_mm)
        self.couple_above_mm = float(couple_above_mm)
        self._ctx = self.mj_model = self._hand = self._pipe = self._mirror = None

    def _setup(self) -> None:
        if self._pipe is not None:
            return
        import torch

        from emr import params
        from emr.robots import RobotHand
        from emr.tasks.dexterous.bimanual import ROBOT_LOCAL_MIRROR
        from emr.tasks.dexterous.config import load_task_config
        from emr.tasks.dexterous.pipeline import DexterousPipeline

        self._hand = RobotHand.from_config(self.hand_name, dtype=torch.float32)
        task = load_task_config(params.task_config_path("dexterous", "mano", self.hand_name))
        task = dataclasses.replace(
            task,
            frax={
                name: (
                    dataclasses.replace(
                        st, filter_frame_window=0, filter_frame_follow=False, surface_wt=40.0, surface_wt_bodies=-1.0
                    )
                    if name == "surface"
                    else st
                )
                for name, st in task.frax.items()
            },
        )
        objective = task.objective
        if self.delta_max_mm_with_parts is not None and (
            self.object_parts or self.object_parts_arctic or self.object_parts_humoto
        ):
            objective = objective.replace(delta_max_mm=float(self.delta_max_mm_with_parts))
        self.task, self.objective = task, objective
        self._pipe = DexterousPipeline(self._hand, task, objective=objective, score=False)
        self._mirror = np.asarray(ROBOT_LOCAL_MIRROR[self.hand_name], dtype=np.float64)

    def release_programs(self) -> None:
        """Drop the hand solver's compiled programs now (they are rebuilt by the next solve)."""
        from emr.solvers.jax_setup import trim_heap

        if self._pipe is not None:
            self._pipe.release()
        trim_heap()

    @property
    def hand(self) -> Any:
        """The robot hand model (set up on first use)."""
        self._setup()
        return self._hand

    @property
    def pipeline(self) -> Any:
        """The dexterous pipeline that runs the frax presets (set up on first use)."""
        self._setup()
        return self._pipe

    def parts_dir(self, clip: Any, side: str) -> Path | None:
        """The convex-parts folder of the side's object for this clip's dataset, or None."""
        ep = clip.dexterous[side].episode
        return (
            None
            if (d := getattr(self, parts_setting((ep.meta or {}).get("dataset"), bool(ep.object_bodies)))) is None
            else Path(d)
        )

    def object(self, clip: Any, side: str) -> Any:
        """Convex parts of the clip's object in that hand's (mirrored for the left) scene, or None (preprocessing, not
        solve time)."""
        from emr.tasks.dexterous.pipeline import clip_object

        return (
            None if (d := self.parts_dir(clip, side)) is None else clip_object(clip.dexterous[side], d, self.max_planes)
        )

    @staticmethod
    def _is_idle_hand(clip: Any, side: str, clearance_m: float = 0.06) -> bool:
        cf = (getattr(clip, "contact_frames", None) or {}).get(side)
        if cf is None or np.asarray(cf, dtype=bool).any() or not hasattr(clip, "hands") or not hasattr(clip, "parts"):
            return False
        return float(hand_object_distance(clip, side, None, clearance_m).min()) >= clearance_m

    @staticmethod
    def _pipeline_name(preset: str) -> str:
        from emr.tasks.dexterous.pipeline import KEYPOINTS, KEYPOINTS_FAST

        return (
            KEYPOINTS if preset == KEYPOINTS_PRESET else KEYPOINTS_FAST if preset == KEYPOINTS_FAST_PRESET else preset
        )

    def _floating_hand(self, clip: Any, side: str, preset: str, run: Any, extra: dict | None = None) -> FloatingHand:
        q = np.asarray(run.q, dtype=np.float64)
        palm = mirror_pose(palm_from_floating(q), self._mirror) if side == "left" else palm_from_floating(q)
        part = contacted_part(clip, side, palm[:, :3, 3])
        timing = dict(run.info.get("timing", {}))
        return FloatingHand(
            side=side,
            preset=preset,
            q=q,
            joint_names=list(self._hand.joint_names),
            fingers=q[:, 6:],
            palm_world=palm,
            part_index=part,
            palm_in_part=np.linalg.inv(clip.part_poses()[np.arange(len(q)), part]) @ palm,
            solve_s=float(timing.get("solve_s", np.nan)),
            fps=float(run.fps),
            timing=timing,
            diagnostics={
                **dict(run.info.get("diagnostics", {})),
                "feasible_frames": run.info.get("feasible_frames"),
                **(extra or {}),
            },
        )

    def solve(
        self, clip: Any, side: str, preset: str = "surface", obj: Any = None, *, idle_checked: bool | None = None
    ) -> FloatingHand:
        """One hand of an :class:`~emr.tasks.hoi.types.HOIInput` clip. ``preset``: a frax variant
        or ``"keypoints"`` (the Keypoints + Object mesh method). ``obj``: the hand's :meth:`object` when already
        built (else built here)."""
        self._setup()
        dex, name = clip.dexterous[side], self._pipeline_name(preset)
        if preset == KEYPOINTS_FAST_PRESET and (obj is not None or self.parts_dir(clip, side) is not None):
            if self._is_idle_hand(clip, side) if idle_checked is None else idle_checked:
                from emr.eval.bench import MethodRun
                from emr.tasks.dexterous.config import InteractionMeshSettings

                res = self._pipe.keypoints.retarget(
                    dex.hand.keypoints,
                    None,
                    None,
                    None,
                    fps=dex.hand.fps,
                    settings=InteractionMeshSettings.fast(),
                    hand=dex.hand,
                    force_idle=True,
                    thumb_map_path=self.objective.init_thumb_map,
                )
                run = MethodRun(
                    name,
                    res.q,
                    None,
                    float(res.timing["total_s"]),
                    float(res.timing["fps"]),
                    {
                        "timing": dict(res.timing),
                        "diagnostics": dict(res.diagnostics),
                        "q_raw": res.q_raw,
                        "q_init": res.q,
                    },
                )
                return self._floating_hand(clip, side, preset, run)
        obj = self.object(clip, side) if obj is None else obj
        if obj is None and self._pipe.needs_keypoints([name]):
            raise ValueError(
                f"floating-hand preset {preset!r} needs the object's convex parts: give object_parts "
                "(GRAB) / object_parts_arctic (ARCTIC) / object_parts_humoto (HUMOTO), or preset 'fast' "
                "(Hand mesh only)"
            )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
                run = self._pipe.retarget_clip(dex, name, obj)
        finally:
            if self.release:
                self._pipe.release()
        return self._floating_hand(clip, side, preset, run)

    def solve_pair(self, clip: Any, preset: str = "surface", *, couple: bool | str = "auto") -> dict[str, FloatingHand]:
        """Both hands, each solved on its own; ``couple``: then the coupled second pass (:meth:`couple`): ``"auto"``
        only when the two hands overlap deeper than ``couple_above_mm``, True always, False never. Each hand's
        ``diagnostics`` keeps ``hand_hand_max_mm`` (before the pass, and after it when it ran)."""
        if (
            isinstance(getattr(clip, "dexterous", None), dict)
            and "right" in clip.dexterous
            and "left" in clip.dexterous
        ):
            idle_r = preset == KEYPOINTS_FAST_PRESET and self._is_idle_hand(clip, "right")
            idle_l = preset == KEYPOINTS_FAST_PRESET and self._is_idle_hand(clip, "left")
            obj_r = None if idle_r else self.object(clip, "right")
            if idle_l:
                obj_l = None
            elif (
                obj_r is not None
                and clip.dexterous["left"].episode.meta.get("mirrored")
                and not clip.dexterous["right"].episode.meta.get("mirrored")
            ):
                from emr.tasks.dexterous.pipeline import mirror_clip_object

                obj_l = mirror_clip_object(obj_r, clip.dexterous["left"])
            else:
                obj_l = self.object(clip, "left")
            objs, idles = {"right": obj_r, "left": obj_l}, {"right": idle_r, "left": idle_l}
            solved = {
                s: self.solve(clip, s, preset, obj=objs[s], idle_checked=idles[s])
                for s in (("left", "right") if idle_r and not idle_l else ("right", "left"))
            }
            hands = {"right": solved["right"], "left": solved["left"]}
        else:
            hands = {s: self.solve(clip, s, preset) for s in SIDES}
        if not couple:
            return hands
        if preset in KEYPOINTS_PRESETS:
            for h in hands.values():
                h.diagnostics.update(hand_hand_max_mm=None, coupled=f"not available for {preset}")
            return hands
        before = self.overlap_mm(hands)
        for h in hands.values():
            h.diagnostics["hand_hand_max_mm"] = before
        if couple == "auto" and before <= self.couple_above_mm:
            return hands
        out = self.couple(clip, {s: h.q for s, h in hands.items()}, preset)
        after = self.overlap_mm(out)
        for s, h in out.items():
            h.diagnostics.update(hand_hand_max_mm_independent=before, hand_hand_max_mm=after)
            h.solve_s += hands[s].solve_s
        return out

    def overlap_mm(self, hands: dict[str, FloatingHand]) -> float:
        """The deepest overlap (mm) of two floating hands
        (:func:`~emr.eval.hoi.floating_hand_overlap`)."""
        pr, pl = hands["right"].palm_world[:, :3, 3], hands["left"].palm_world[:, :3, 3]
        if len(pr) == 0 or float((d_palm := np.linalg.norm(pr - pl, axis=1)).min()) >= 0.44:
            return 0.0
        from emr.eval.hoi import build_context, floating_hand_overlap

        if self._ctx is None:
            self._ctx = build_context(self.robot, mj=self.mj_model)
        idx = np.flatnonzero(d_palm < 0.44)
        return 1e3 * float(
            floating_hand_overlap(
                self._ctx,
                {s: h.palm_world[idx] for s, h in hands.items()},
                {s: h.fingers[idx] for s, h in hands.items()},
            ).max()
        )

    def couple(
        self, clip: Any, q: dict[str, np.ndarray], preset: str = "surface", order: tuple[str, ...] = ("right", "left")
    ) -> dict[str, FloatingHand]:
        """The coupled second pass: each hand of ``order`` is solved again with the other hand, fixed at its latest
        solution, as an obstacle (one convex part per link), warm-started from its own solution ``q[side]``."""
        from emr.eval.bench import MethodRun

        self._setup()
        if preset in KEYPOINTS_PRESETS:
            raise ValueError(
                f"the coupled pass re-runs a frax preset on its keypoint prior: not available for {preset!r}"
            )
        q, out = {s: np.asarray(v, dtype=np.float64) for s, v in q.items()}, {}
        for side in order:
            other = "left" if side == "right" else "right"
            obj, cavity = self._object_with_hand(clip, side, q[other])
            if self._pipe.settings(preset).init_source != "keypoints":
                raise ValueError(f"the coupled pass warm-starts through the keypoint prior: preset {preset!r} has none")
            warm = MethodRun("warm_start", q[side], None, 0.0, 0.0, {"timing": {"solve_s": 0.0}})
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
                    run = self._pipe.run_frax(clip.dexterous[side], preset, obj, prior=warm, cavity=cavity)
            finally:
                if self.release:
                    self._pipe.release()
            out[side] = self._floating_hand(
                clip, side, preset, run, {"coupled": f"second pass against the {other} hand"}
            )
            q[side] = out[side].q
        return out

    def _object_with_hand(self, clip: Any, side: str, q_other: np.ndarray) -> tuple[Any, Any]:
        import torch
        from scipy.spatial import ConvexHull

        from emr.tasks.dexterous.object_parts import ConvexPartsObject, load_object_parts
        from emr.tasks.dexterous.pipeline import cavity_plug

        dex = clip.dexterous[side]
        ep = clip.dexterous[side].episode
        d = self.parts_dir(clip, side)
        if d is None:
            raise ValueError("the coupled pass needs the object's convex parts")
        bodies = (
            [(load_object_parts(d, f"{ep.meta['object']}/{b.name}"), b.poses) for b in ep.object_bodies]
            if ep.object_bodies
            else [(load_object_parts(d, ep.meta["object"]), ep.object_poses)]
        )
        if ep.meta.get("mirrored"):
            bodies = [([p @ MIRROR_X for p in ps], P) for ps, P in bodies]
        cavity, mm = None, float(self._pipe.settings("surface").cavity_plug_mm)
        if (
            mm >= 0
            and not ep.object_bodies
            and (pl := cavity_plug(dex, ConvexPartsObject.from_bodies(bodies, max_planes=self.max_planes), mm))
            is not None
        ):
            cavity = pl[1]
            if pl[0] is not None:
                bodies = [(list(pl[0].parts), ep.object_poses)]
        n_obj, hand = sum(len(ps) for ps, _ in bodies), self._hand
        with torch.no_grad():
            L = hand.link_poses(torch.as_tensor(q_other, dtype=hand.dtype)).double().cpu().numpy()
        local = hand.hand_surface_local.double().cpu().numpy()
        for link, a, b in hand._surface_runs:
            if len(pts := local[a:b]) >= 4:
                bodies.append(([pts[ConvexHull(pts).vertices] @ self._mirror], mirror_pose(L[:, link], self._mirror)))
        obj = ConvexPartsObject.from_bodies(bodies, max_planes=self.max_planes, near_hand_m=None)
        grow = 1e-3 * (self.pair_margin_mm + max(0.0, float(self.objective.delta_max_mm) - self.pair_delta_mm))
        for k in range(n_obj, obj.num_parts):
            n = obj.planes_per_part[k]
            obj.equations[k, :n, 3] -= grow * np.linalg.norm(obj.equations[k, :n, :3], axis=1)
            obj.plane_widths[k, :n] += grow
            obj.part_radii[k] += grow
        obj.radius += grow
        return obj, cavity


@dataclass
class HandPlan:
    """The hand stage's plan for both hands, which the body solve follows: ``fingers [T, 2, F]``, the palm in its
    contacted part's frame ``palm_in_part [T, 2, 4, 4]`` and that part ``part [T, 2]``, the free-hand palm
    ``palm_free``, the palm-target ``blend`` and ``contact`` weights ``[T, 2]``, the hand spheres, solve time and
    diagnostics."""

    side_names: tuple[str, str]
    fingers: np.ndarray
    palm_in_part: np.ndarray
    part: np.ndarray
    palm_free: np.ndarray
    blend: np.ndarray
    contact: np.ndarray
    hand_spheres: np.ndarray
    solve_s: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def wrist_row_planes(limits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows ``n . a <= b`` keeping the forearm direction in the wrist-yaw link frame, ``a = (cos y cos p, -sin y cos p,
    sin p)`` at wrist pitch ``p`` and yaw ``y``, inside the URDF limits ``[3, 2]`` (roll, pitch, yaw). Returns ``n
    [4, 3]``, ``b [4]`` and the rows that can bind ``[4]``."""
    (p_lo, p_hi), (y_lo, y_hi) = limits[1], limits[2]
    n = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [-np.sin(y_hi), -np.cos(y_hi), 0.0], [np.sin(y_lo), np.cos(y_lo), 0.0]]
    )
    yaw = bool(y_hi - y_lo < np.pi)
    return (
        n,
        np.array([np.sin(min(p_hi, np.pi / 2)), -np.sin(max(p_lo, -np.pi / 2)), 0.0, 0.0]),
        np.array([p_hi < np.pi / 2, p_lo > -np.pi / 2, yaw, yaw]),
    )


def wrist_angles(
    palm_R: np.ndarray, forearm: np.ndarray, mount_R: np.ndarray, frame: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Wrist pitch and yaw ``[T]`` (rad) of hand roots ``palm_R [T, 3, 3]`` mounted by ``mount_R`` on a forearm along
    ``forearm [T, 3]`` (unit, the elbow link's x axis), read as :func:`wrist_row_planes`' ``a``. ``frame``: the
    wrist's canonical frame (None: the identity, the G1 / H2 roll, pitch, yaw wrist)."""
    if frame is not None and not np.array_equal(frame, np.eye(3)):
        mount_R = np.asarray(frame) @ mount_R
    a = np.einsum("ij,tkj,tk->ti", mount_R, palm_R, forearm)
    return np.arcsin(np.clip(a[:, 2], -1.0, 1.0)), np.arctan2(-a[:, 1], a[:, 0])


def keyframes(
    cls: np.ndarray,
    part: np.ndarray,
    feat_part: np.ndarray,
    feat_palm: np.ndarray,
    hold_stride: int,
    free_stride: int,
    tol: float,
) -> np.ndarray:
    """Increasing frames to solve. ``cls [T]``: FAR / NEAR / HELD; a change of ``cls`` or ``part`` makes keyframes on
    both sides of it. Within a span, each next keyframe is the farthest one, at most ``hold_stride`` (HELD) /
    ``free_stride`` frames on, whose straight line from the last one passes every frame in between within ``tol`` (m)
    for each point of the frame's features (``feat_part`` on HELD frames, ``feat_palm`` on NEAR and FAR ones)."""
    T, brk = len(cls), np.r_[True, (cls[1:] != cls[:-1]) | (part[1:] != part[:-1]), True]
    keys = [0]
    a = 0
    tol2 = tol * tol
    while a < T - 1:
        if brk[a + 1]:
            a += 1
            keys.append(a)
            continue
        end = a + 1 + int(np.argmax(brk[a + 2 :])) if a + 2 <= T else a + 1
        c = int(cls[a])
        f, b = (feat_part if c == HELD else feat_palm), min(a + (hold_stride if c == HELD else free_stride), end)
        while b > a + 1:
            diff = f[a + 1 : b] - (f[a] + ((np.arange(a + 1, b) - a) / (b - a))[:, None, None] * (f[b] - f[a]))
            if float(np.max(np.sum(diff * diff, axis=-1))) <= tol2:
                break
            b -= 1
        keys.append(b)
        a = b
    return np.asarray(keys, np.int64)


def interpolate(
    q: np.ndarray,
    keys: np.ndarray,
    held: np.ndarray,
    R_in: np.ndarray,
    o_in: np.ndarray,
    X: np.ndarray,
    *,
    pchip: bool = False,
) -> np.ndarray:
    """``q_solver [T, nq]`` with the frames between ``keys`` filled: fingers linearly (or monotone cubic Hermite when
    ``pchip``); the root on frames between two HELD keyframes (``held [T]``) as a pose in the part frame ``X [T, 4,
    4]`` (slerp and lerp), elsewhere as the offset ``q[:, :6]`` from ``(R_in, o_in)``."""
    out = np.array(q, dtype=np.float64, copy=True)
    if len(keys) >= (T := len(out)):
        return out
    is_key = np.zeros(T, dtype=bool)
    is_key[keys] = True
    if not len(t := np.flatnonzero(~is_key)):
        return out
    ib = np.searchsorted(keys, t)
    ia = ib - 1
    a, b = keys[ia], keys[ib]
    s, use_pchip = (t - a) / (b - a), pchip and len(keys) >= 4
    out[t, 6:] = (
        PchipInterpolator(keys, out[keys, 6:], axis=0)(t)
        if use_pchip
        else out[a, 6:] + s[:, None] * (out[b, 6:] - out[a, 6:])
    )
    is_held = held[a] & held[b]
    if not is_held.all():
        tf = t[~is_held]
        af = a[~is_held]
        bf = b[~is_held]
        sf = s[~is_held]
        out[tf, :6] = (
            PchipInterpolator(keys, out[keys, :6], axis=0)(tf)
            if use_pchip
            else out[af, :6] + sf[:, None] * (out[bf, :6] - out[af, :6])
        )
    if is_held.any():
        th = t[is_held]
        ah = a[is_held]
        bh = b[is_held]
        sh = s[is_held]
        iah = ia[is_held]
        uk, inv = np.unique(np.r_[ah, bh], return_inverse=True)
        ia_u, ib_u = inv[: len(th)], inv[len(th) :]
        Rw_u = R_in[uk] @ _euler_xyz_to_matrix(out[uk, 3:6])
        pw_u = o_in[uk] + np.einsum("tij,tj->ti", R_in[uk], out[uk, :3])
        Ry_u = np.einsum("tji,tjk->tik", X[uk, :3, :3], Rw_u)
        py_u = np.einsum("tji,tj->ti", X[uk, :3, :3], pw_u - X[uk, :3, 3])
        uspan, span_inv = np.unique(iah, return_inverse=True)
        fo = np.searchsorted(iah, uspan)
        dvec_s = _matrix_to_rotvec(np.einsum("sji,sjk->sik", Ry_u[ia_u[fo]], Ry_u[ib_u[fo]]))
        R_t = X[th, :3, :3] @ (Ry_u[ia_u] @ Rotation.from_rotvec(sh[:, None] * dvec_s[span_inv]).as_matrix())
        p_t = X[th, :3, 3] + np.einsum(
            "tij,tj->ti", X[th, :3, :3], py_u[ia_u] + sh[:, None] * (py_u[ib_u] - py_u[ia_u])
        )
        out[th, :3] = np.einsum("tji,tj->ti", R_in[th], p_t - o_in[th])
        out[th, 3:6] = Rotation.from_matrix(np.einsum("tji,tjk->tik", R_in[th], R_t)).as_euler("XYZ")
    return out


def world_q(q: np.ndarray, R_in: np.ndarray, o_in: np.ndarray) -> np.ndarray:
    """``[T, 6 + n]`` floating-hand configurations (root translation, continuous axis-angle, joints) of solver states
    ``q [T, nq]`` posed in the frames ``(R_in, o_in)``."""
    return np.concatenate(
        [
            o_in + np.einsum("tij,tj->ti", R_in, q[:, :3]),
            unwrap_rotvec(_matrix_to_rotvec(R_in @ _euler_xyz_to_matrix(q[:, 3:6]))),
            q[:, 6:],
        ],
        1,
    )


def sg_filtered(q: np.ndarray, window: int, order: int) -> np.ndarray:
    """``q [T, d]`` through the solver's output Savitzky-Golay filter (window cut to the clip)."""
    win = min(int(window), len(q) if len(q) % 2 else len(q) - 1)
    return savgol_filter(q, window_length=win, polyorder=order, axis=0, mode="interp") if win > order else q


class HandStage:
    """The hand stage of ``two_stage`` and ``hand_first`` (module docstring). ``cfg``: the method's settings (a mapping
    or an object with those attributes): the hand, the convex-parts folders, the palm-target settings
    (``contact_ramp``, ``near_m``, ``far_m``, ``near_pos_sigma_frames``, ``near_rot_sigma_frames``,
    ``free_sigma_frames``) and the solve's (:data:`DEFAULTS`)."""

    kind = "hand_stage"

    def __init__(self, robot: str, cfg: Any = None) -> None:
        from emr.robots.hoi_robot import HOIRobotConfig

        self.robot = robot
        self.cfg = {} if cfg is None else cfg
        self.hoi_cfg = HOIRobotConfig.load(robot)
        self.solver = FloatingHandSolver(
            self.setting("hand") or self.hoi_cfg.hand,
            object_parts=self.setting("object_parts"),
            object_parts_arctic=self.setting("object_parts_arctic"),
            object_parts_humoto=self.setting("object_parts_humoto"),
            max_planes=int(self.setting("object_max_planes")),
            delta_max_mm_with_parts=self.setting("delta_max_mm_with_parts"),
            release=False,
            robot=robot,
        )
        self._spheres: dict[str, Any] | None = None
        self.joint_names = list(self._sphere_data()["hand"].joint_names)
        self._chains: dict[str, Any] = {}
        self.wrist = {s: None if self.setting("wrist_rows") is False else self._wrist_rows(s) for s in SIDES}
        self._kp = self._prior = None
        self._inputs: dict[Any, Any] = {}
        self._last_edges: dict[str, list | None] = {}

    def setting(self, key: str) -> Any:
        """The setting ``key`` of ``cfg`` (None: :data:`DEFAULTS`)."""
        v = self.cfg.get(key) if isinstance(self.cfg, dict) else getattr(self.cfg, key, None)
        return DEFAULTS.get(key) if v is None else v

    @property
    def retargeter(self) -> Any:
        """The keypoints method's retargeter with the stage's topology stride."""
        if self._kp is None:
            from emr.tasks.dexterous.config import InteractionMeshSettings
            from emr.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

            st = replace(
                InteractionMeshSettings(),
                topology_stride=int(self.setting("topology_stride")),
                topology_span=int(self.setting("topology_span")),
                topology_disp_tol=float(self.setting("topology_disp_tol")),
                **{**DEFAULTS["solver"], **dict(self.setting("solver"))},
            )
            self._kp = InteractionMeshRetargeter(self._sphere_data()["hand"], st)
        return self._kp

    @property
    def initializer(self) -> Any:
        """The dexterous geometric initializer of the hand (the free-hand prior's fingers)."""
        if self._prior is None:
            from emr.tasks.dexterous.setup import DexterousSetup

            self._prior = DexterousSetup(self.solver.hand, self.solver.objective).initializer
        return self._prior

    def release_programs(self) -> None:
        """Drop the compiled programs of the floating-hand solver and the keypoints retargeter."""
        from emr.solvers.jax_setup import trim_heap

        self.solver.release_programs()
        if self._kp is not None:
            self._kp.release()
        trim_heap()

    def wrist_chain(self, side: str) -> Any:
        """The side's :class:`~emr.robots.hoi_robot.WristChain` (read once)."""
        if side not in self._chains:
            self._chains[side] = self.hoi_cfg.wrist_chain(side)
        return self._chains[side]

    def _wrist_rows(self, side: str) -> dict[str, np.ndarray] | None:
        try:
            ch = self.wrist_chain(side)
        except ValueError as err:
            if self.setting("wrist_rows") is True:
                raise
            warnings.warn(f"two_stage: no wrist-range rows on {self.robot} ({err})", stacklevel=2)
            return None
        n, b, on = wrist_row_planes(ch.limits)
        if not on.any():
            return None
        Q = self.hoi_cfg.mount_transform(side)[:3, :3]
        C = Q @ self.hoi_cfg.hand_mirror if side == "left" else Q
        return {"n": n @ (C if ch.canonical else ch.frame @ C), "b": b, "on": on.astype(np.float64)}

    def forearm(self, clip: Any, side: str) -> np.ndarray:
        """``[T, 3]`` unit human forearm (elbow -> wrist) in the side's solve scene (mirrored for the left)."""
        b = clip.body
        f = b.positions[:, b.index(f"{side}_wrist")] - b.positions[:, b.index(f"{side}_elbow")]
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        return f @ MIRROR_X if side == "left" else f

    def wrist_outside(self, clip: Any, side: str, palm_R: np.ndarray, tol: float = 1e-3) -> float:
        """Share of frames whose palm rotation ``palm_R [T, 3, 3]`` has its wrist pitch or yaw relative to the human
        forearm more than ``tol`` (rad) outside the URDF box."""
        f, ch = self.forearm(clip, side), self.wrist_chain(side)
        pitch, yaw = wrist_angles(
            palm_R, f @ MIRROR_X if side == "left" else f, self.hoi_cfg.mount_transform(side)[:3, :3], ch.frame
        )
        lim = ch.limits
        return float(
            (
                (pitch < lim[1, 0] - tol)
                | (pitch > lim[1, 1] + tol)
                | (yaw < lim[2, 0] - tol)
                | (yaw > lim[2, 1] + tol)
            ).mean()
        )

    def wrist_inputs(self, side: str, R_in: np.ndarray, forearm: np.ndarray) -> dict[str, np.ndarray] | None:
        """:meth:`InteractionMeshRetargeter.solve_frames`' ``wrist`` rows for frames posed in ``R_in [F, 3, 3]``."""
        if (w := self.wrist[side]) is None:
            return None
        F = len(R_in)
        return {
            "n": np.broadcast_to(w["n"], (F, 4, 3)),
            "b": np.broadcast_to(w["b"], (F, 4)),
            "g": np.einsum("tji,tj->ti", R_in, forearm),
            "on": np.broadcast_to(w["on"], (F, 4)),
        }

    def _inputs_of(self, clip: Any, side: str) -> dict[str, Any]:
        from emr.tasks.dexterous.pipeline import cavity_plug

        key = (id(clip), side)
        cached = self._inputs.get(key)
        if cached is not None and cached[0] is clip:
            return cached[1]
        if len(self._inputs) >= 16:
            self._inputs.pop(next(iter(self._inputs)))
        kp = self.retargeter
        dex, st = clip.dexterous[side], kp.settings
        ep = dex.episode
        if (obj := self.solver.object(clip, side)) is None:
            raise ValueError(
                f"hand stage: clip {getattr(clip, 'name', '?')} has no convex parts for its object "
                "(object_parts / object_parts_arctic / object_parts_humoto)"
            )
        plug = cavity_plug(dex, obj, float(st.cavity_plug_mm)) if st.cavity_plug_mm >= 0 else None
        L = np.asarray(dex.hand.keypoints, np.float64)
        mesh = list(ep.object_bodies) if ep.object_bodies else ep.object_mesh
        R_in, o_in = kp.keypoint_palm_frames(L)
        out = {
            "L": L,
            "mesh": mesh,
            "poses": ep.object_poses,
            "fps": float(dex.hand.fps),
            "parts": obj if plug is None or plug[0] is None else plug[0],
            "R_in": R_in,
            "o_in": o_in,
            "samples": kp.object_sample_sets(L, mesh, ep.object_poses),
        }
        self._inputs[key] = (clip, out)
        return out

    def _free_hand(self, clip: Any, side: str) -> tuple[np.ndarray, dict[str, float]]:
        from emr import params
        from emr.tasks.dexterous.config import load_task_config

        dex, kp = clip.dexterous[side], self.retargeter
        st = kp.settings
        if not hasattr(self, "_thumb_map_path"):
            self._thumb_map_path = load_task_config(
                params.task_config_path("dexterous", "mano", self.solver.hand_name)
            ).objective.init_thumb_map
        t0 = time.perf_counter()
        f_win = max(int(st.output_sg_window), 13) if st.output_sg_window > 1 else st.output_sg_window
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
            q_card = kp.fast_kinematic_free_hand(
                np.asarray(dex.hand.keypoints, np.float64),
                hand=dex.hand,
                sg_window=f_win,
                sg_order=st.output_sg_order,
                thumb_map_path=self._thumb_map_path,
            )[0]
        return np.asarray(q_card, np.float64), {"solve_s": time.perf_counter() - t0, "compile_s": 0.0}

    def _idle_hand(self, clip: Any, side: str) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
        """An idle hand (:meth:`solve`): the free-hand prior's palm, the fingers solved on it on keyframes every
        ``idle_keyframe_stride`` frames, then interpolated and filtered as :meth:`_solve_side`'s fingers are. The hand
        is far from the object (its interaction-mesh weights decay with distance), so its object samples are spread
        evenly over the object's vertices (:meth:`_even_samples`) instead of drawn near the fingertips, and its parts
        go without the cavity plug."""
        q0, timing = self._free_hand(clip, side)
        kp, t0 = self.retargeter, time.perf_counter()
        dex, st, T = clip.dexterous[side], kp.settings, len(q0)
        L, ep = np.asarray(dex.hand.keypoints, np.float64), dex.episode
        keys = np.unique(np.r_[np.arange(0, T, max(int(self.setting("idle_keyframe_stride")), 1)), T - 1])
        mesh = list(ep.object_bodies) if ep.object_bodies else ep.object_mesh
        data = kp.frame_data(
            L,
            mesh,
            ep.object_poses,
            self.solver.object(clip, side),
            float(dex.hand.fps),
            palm_frame=(Rotation.from_rotvec(q0[:, 3:6]).as_matrix(), q0[:, :3]),
            frames=keys,
            samples=self._even_samples(mesh, ep.object_poses, T, int(st.object_samples)),
        )
        F = len(keys)
        lo = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_lower)], (F, 1))
        hi = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_upper)], (F, 1))
        res = kp.solve_frames(data, lo=lo, hi=hi)
        fingers = res["q"][:, 6:] if F == T else PchipInterpolator(keys, res["q"][:, 6:], axis=0)(np.arange(T))
        f_win = max(int(st.output_sg_window), 13) if st.output_sg_window > 1 else st.output_sg_window
        q = np.array(q0, copy=True)
        q[:, 6:] = sg_filtered(fingers, f_win, st.output_sg_order)
        e_prior, e_solved = (self.pinch_error(f, L) for f in (q0[:, 6:], q[:, 6:]))
        if e_prior < e_solved:
            q = q0
        timing["solve_s"] += time.perf_counter() - t0 - res["compile_s"]
        timing["compile_s"] += res["compile_s"]
        return (
            q,
            timing,
            {
                "solved_frames": int(F),
                "resolved_frames": 0,
                "frames": int(T),
                "idle_pinch_mm_prior": 1e3 * e_prior,
                "idle_pinch_mm_solved": 1e3 * e_solved,
                "idle_fingers": "prior" if q is q0 else "solved",
            },
        )

    @staticmethod
    def _even_samples(mesh: Any, poses: Any, T: int, count: int) -> list[tuple]:
        """Object samples in :meth:`~InteractionMeshRetargeter.object_sample_sets`' form, ``count`` in all, spread
        evenly over the bodies' vertices (shared by surface area, at least one per body) and paired with their poses on
        the ``T`` frames."""
        bodies = [(b.mesh, b.poses) for b in mesh] if isinstance(mesh, (list, tuple)) else [(mesh, poses)]
        area = np.array([float(m.area) for m, _ in bodies])
        counts = np.maximum(np.round(count * area / area.sum()).astype(int), 1)
        out = []
        for (m, P), n in zip(bodies, counts, strict=True):
            V = np.asarray(m.vertices, np.float64)
            out.append(
                (
                    V[np.linspace(0, len(V) - 1, min(int(n), len(V))).astype(int)],
                    np.asarray(P, np.float64).reshape(T, 4, 4),
                )
            )
        return out

    def pinch_error(self, fingers: np.ndarray, keypoints: np.ndarray) -> float:
        """Mean absolute difference (m) between the robot hand's thumb-tip-to-fingertip distances at joint angles
        ``fingers [T, F]`` and the human's at ``keypoints [T, 21, 3]`` (0.0 without a keypoint map for the hand)."""
        if (kmap := KEYPOINT_MAPS.get(self.solver.hand_name)) is None:
            return 0.0
        data = self._sphere_data()
        names = list(data["hand"].link_names)
        tips = [names.index(kmap.links[i]) for i in FINGERTIPS]
        p = self._fk_np(data["fk"], np.asarray(fingers, np.float64))[1][:, tips]
        L = np.asarray(keypoints, np.float64)[:, list(FINGERTIPS)]
        d_r, d_h = (np.linalg.norm(x[:, 1:] - x[:, :1], axis=-1) for x in (p, L))
        return float(np.abs(d_r - d_h).mean())

    def _solve_side(
        self, clip: Any, side: str, cls: np.ndarray, part: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
        kp = self.retargeter
        st, inp = kp.settings, self._inputs_of(clip, side)
        L = inp["L"]
        R_in = inp["R_in"]
        o_in = inp["o_in"]
        T, X = len(L), clip.part_poses()[np.arange(len(part)), part]
        if side == "left":
            W = np.diag([-1.0, 1.0, 1.0, 1.0])
            X = W @ X @ W
        forearm = self.forearm(clip, side) if self.wrist[side] is not None else None
        held, multi_part = (cls == HELD), (len(clip.parts) > 1)
        timing = {
            "select_s": 0.0,
            "topology_s": 0.0,
            "scan_s": 0.0,
            "check_s": 0.0,
            "interp_s": 0.0,
            "filter_s": 0.0,
            "compile_s": 0.0,
        }

        def solve(
            frames: np.ndarray,
            q_warm: np.ndarray | None = None,
            warm: np.ndarray | None = None,
            reuse_edges: list | None = None,
        ) -> tuple[np.ndarray, np.ndarray, list]:
            data = kp.frame_data(
                L,
                inp["mesh"],
                inp["poses"],
                inp["parts"],
                inp["fps"],
                frames=frames,
                samples=inp["samples"],
                reuse_edges=reuse_edges,
            )
            timing["topology_s"] += data["topology_s"]
            if q_warm is not None:
                data["fr"]["first"][:] = 0.0
                data["fr"]["w_smooth"][:] = st.smooth_weight * (st.reference_fps / inp["fps"]) ** 2
            res = kp.solve_frames(
                data,
                wrist=None if forearm is None else self.wrist_inputs(side, R_in[frames], forearm[frames]),
                q_warm=q_warm,
                warm=warm,
            )
            timing["scan_s"] += res["scan_s"]
            timing["compile_s"] += res["compile_s"]
            self.last_iters = res["n2"]
            return res["q"], 1e-3 * res["pen_mm"], data["delaunay_edges"]

        t0 = time.perf_counter()
        hold_st, free_st = int(self.setting("hold_keyframe_stride")), int(self.setting("free_keyframe_stride"))
        if hold_st == 1 and free_st == 1:
            keys = np.arange(T, dtype=np.int64)
        else:
            keys = keyframes(
                cls,
                part,
                (L - X[:, None, :3, 3]) @ X[:, :3, :3],
                (L - o_in[:, None]) @ R_in,
                hold_st,
                free_st,
                1e-3 * float(self.setting("keyframe_tol_mm")),
            )
            if multi_part and held.any():
                hd = held.copy()
                for d_i in (1, 2):
                    hd[:-d_i] |= held[d_i:]
                    hd[d_i:] |= held[:-d_i]
                keys = np.union1d(keys, np.flatnonzero(hd))
        timing["select_s"] = time.perf_counter() - t0
        q = np.zeros((T, 6 + kp.model.n_joints))
        q[keys], key_depth, key_edges = solve(keys)
        self._last_edges[side] = key_edges
        key_iters, n_resolved = float(np.mean(self.last_iters)), 0
        if len(keys) < T:
            t0 = time.perf_counter()
            q = interpolate(q, keys, held, R_in, o_in, X, pchip=True)
            timing["interp_s"], t0 = time.perf_counter() - t0, time.perf_counter()
            is_key = np.zeros(T, dtype=bool)
            is_key[keys] = True
            c_s, bad = 0.0, np.zeros(0, np.int64)
            if len(cand := np.flatnonzero(~is_key & (cls != FAR))):
                d_key = np.maximum(key_depth, 0.0)
                depth_c, c_s = kp.frame_depths(kp.part_planes(inp["parts"], R_in[cand], o_in[cand], cand), q[cand])
                after = np.searchsorted(keys, cand)
                bad = cand[
                    depth_c
                    > np.minimum(
                        np.minimum(d_key[after - 1], d_key[after]) + 1e-3 * float(self.setting("resolve_depth_mm")),
                        4.0e-3,
                    )
                ]
            timing["compile_s"] += c_s
            timing["check_s"] = time.perf_counter() - t0 - c_s
            if len(bad):
                span_frames = np.unique(
                    np.concatenate(
                        [np.arange(keys[i - 1] + 1, keys[i] + 1) for i in np.unique(np.searchsorted(keys, bad))]
                    )
                )
                n_resolved, run_start = int(np.sum(~is_key[span_frames])), np.r_[True, np.diff(span_frames) > 1]
                q_warm = np.zeros((len(span_frames), q.shape[1]))
                q_warm[run_start] = q[span_frames[run_start] - 1]
                q[span_frames] = solve(
                    span_frames, q_warm=q_warm, warm=run_start.astype(np.float64), reuse_edges=key_edges
                )[0]
        t0, wq = time.perf_counter(), world_q(q, R_in, o_in)
        f_win = (
            max(int(st.output_sg_window), 9 if multi_part else 13) if st.output_sg_window > 1 else st.output_sg_window
        )
        out = np.concatenate(
            [
                sg_filtered(wq[:, :6], st.output_sg_window, st.output_sg_order),
                sg_filtered(wq[:, 6:], f_win, st.output_sg_order),
            ],
            1,
        )
        timing["filter_s"] = time.perf_counter() - t0
        timing["solve_s"] = sum(v for k, v in timing.items() if k != "compile_s")
        return (
            out,
            timing,
            {
                "solved_frames": int(len(keys)),
                "resolved_frames": n_resolved,
                "frames": int(T),
                "key_iters_mean": key_iters,
            },
        )

    def _blends(self, clip: Any, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ramp = int(self.setting("contact_ramp"))
        near_m = float(self.setting("near_m"))
        far_m = float(self.setting("far_m"))
        mask = np.asarray(clip.contact_frames[side], bool)
        c = contact_blend(mask, ramp)
        return mask, c, np.maximum(c, distance_blend(hand_object_distance(clip, side, c < 1.0, far_m), near_m, far_m))

    def _palm(self, q: np.ndarray, side: str) -> np.ndarray:
        return mirror_pose(palm_from_floating(q), self.hoi_cfg.hand_mirror) if side == "left" else palm_from_floating(q)

    def _fill(
        self,
        acc: dict[str, np.ndarray],
        clip: Any,
        scene: Any,
        k: int,
        side: str,
        q: np.ndarray,
        P: np.ndarray,
        blends: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        mask, c, a = blends
        acc["part"][:, k] = contacted_part(clip, side, P[:, :3, 3])
        P = smooth_off_contact(
            P,
            mask,
            int(self.setting("contact_ramp")),
            float(self.setting("near_pos_sigma_frames")),
            float(self.setting("near_rot_sigma_frames")),
        )
        acc["fingers"][:, k] = q[:, 6:]
        acc["contact"][:, k] = c
        acc["blend"][:, k] = a
        acc["palm_in_part"][:, k] = np.linalg.inv(clip.part_poses()[np.arange(len(P)), acc["part"][:, k]]) @ P
        acc["palm_free"][:, k] = scene.poses(smooth_poses(P, float(self.setting("free_sigma_frames"))))

    def _acc(self, T: int) -> dict[str, np.ndarray]:
        return {
            "fingers": np.zeros((T, 2, len(self.joint_names))),
            "palm_in_part": np.zeros((T, 2, 4, 4)),
            "part": np.zeros((T, 2), np.int64),
            "palm_free": np.zeros((T, 2, 4, 4)),
            "blend": np.zeros((T, 2)),
            "contact": np.zeros((T, 2)),
        }

    def plan_from_floating(
        self,
        clip: Any,
        scene: Any,
        floating: dict[str, np.ndarray],
        *,
        solve_s: float = 0.0,
        diagnostics: dict[str, Any] | None = None,
    ) -> HandPlan:
        """The :class:`HandPlan` of floating-hand solutions ``floating`` (per side ``[T, 6 + n]``, the hand's own scene)
        under the scene map ``scene``."""
        acc, self.last_q, t0 = (
            self._acc(clip.num_frames),
            {s: np.asarray(floating[s], dtype=np.float64) for s in SIDES},
            time.perf_counter(),
        )
        for k, side in enumerate(SIDES):
            self._fill(
                acc,
                clip,
                scene,
                k,
                side,
                self.last_q[side],
                self._palm(self.last_q[side], side),
                self._blends(clip, side),
            )
        spheres, prep_s = self.hand_spheres(acc["fingers"]), time.perf_counter() - t0
        return HandPlan(
            side_names=SIDES,
            **acc,
            hand_spheres=spheres,
            solve_s=solve_s + prep_s,
            diagnostics={
                "compile_s": 0.0,
                "spheres_s": prep_s,
                "wrist_rows": dict.fromkeys(SIDES, False),
                **(diagnostics or {}),
            },
        )

    def solve(self, clip: Any, scene: Any) -> HandPlan:
        """The :class:`HandPlan` of ``clip`` (an ``HOIInput``) under the scene map ``scene``."""
        if (preset := str(self.setting("preset") or KEYPOINTS_PRESET)) not in KEYPOINTS_PRESETS:
            pair = self.solver.solve_pair(clip, preset=preset)
            diag = {
                "compile_s": sum(float(h.timing.get("compile_s", 0.0)) for h in pair.values()),
                **{f"{s}_feasible_frames": pair[s].diagnostics.get("feasible_frames") for s in SIDES},
            }
            return self.plan_from_floating(
                clip,
                scene,
                {s: pair[s].q for s in SIDES},
                solve_s=sum(float(h.solve_s) for h in pair.values()),
                diagnostics=diag,
            )
        T, acc = clip.num_frames, self._acc(clip.num_frames)
        solve_s = 0.0
        compile_s = 0.0
        diag: dict[str, Any] = {}
        self.last_q = {}
        self._last_edges = {}
        bypass = self.setting("idle_bypass")
        bypass = preset == KEYPOINTS_FAST_PRESET if bypass is None else bool(bypass)
        for k, side in enumerate(SIDES):
            t0 = time.perf_counter()
            blends = self._blends(clip, side)
            mask, _, a = blends
            idle = not mask.any() and not (a > 0).any()
            cls, hp = np.where(mask, HELD, np.where(a > 0, NEAR, FAR)), clip.dexterous[side].hand.keypoints[:, 0]
            pre_part = contacted_part(clip, side, hp @ MIRROR_X if side == "left" else hp)
            plan_s = time.perf_counter() - t0
            if idle and (bypass or self.solver.parts_dir(clip, side) is None):
                q, timing = self._free_hand(clip, side)
                sd: dict[str, Any] = {"solved_frames": 0, "resolved_frames": 0, "frames": T}
            elif idle:
                q, timing, sd = self._idle_hand(clip, side)
            else:
                q, timing, sd = self._solve_side(clip, side, cls, pre_part)
            sd.update(idle=idle, idle_bypass=idle and sd["solved_frames"] == 0)
            t0, self.last_q[side], P = time.perf_counter(), q, self._palm(q, side)
            if self.wrist[side] is not None and not sd["idle_bypass"]:
                diag[f"{side}_wrist_outside_frac"] = self.wrist_outside(clip, side, P[:, :3, :3])
            self._fill(acc, clip, scene, k, side, q, P, blends)
            plan_s += time.perf_counter() - t0
            solve_s += timing["solve_s"] + plan_s
            compile_s += timing["compile_s"]
            diag.update(
                {f"{side}_{key}": v for key, v in sd.items()},
                **{f"{side}_{key}": float(v) for key, v in timing.items() if key != "compile_s"},
                **{f"{side}_plan_s": plan_s},
            )
        t0, spheres = time.perf_counter(), self.hand_spheres(acc["fingers"])
        spheres_s = time.perf_counter() - t0
        diag.update(
            spheres_s=spheres_s,
            compile_s=compile_s,
            wrist_rows={s: self.wrist[s] is not None for s in SIDES},
        )
        return HandPlan(
            side_names=SIDES, **acc, hand_spheres=spheres, solve_s=solve_s + spheres_s, diagnostics=diag
        )

    def refit(
        self,
        clip: Any,
        plan: HandPlan,
        palm_achieved: np.ndarray,
        mask: np.ndarray,
        part_poses: np.ndarray | None = None,
    ) -> np.ndarray:
        """``[T, 2, F]`` the plan's fingers, solved again on the frames ``mask [T, 2]`` with the palm held at
        ``palm_achieved [T, 2, 4, 4]`` (robot world, on the parts ``part_poses``; default: the clip's). Each frame
        starts from, and is smoothed toward, the plan's fingers; frames outside ``mask`` keep them."""
        kp = self.retargeter
        st = kp.settings
        out = np.array(plan.fingers, dtype=np.float64, copy=True)
        human = clip.part_poses()
        robot_parts = human if part_poses is None else np.asarray(part_poses, np.float64)
        self.last_refit: dict[str, Any] = {"solve_s": 0.0, "compile_s": 0.0}
        for k, side in enumerate(SIDES):
            if not len(frames := np.flatnonzero(np.asarray(mask)[:, k])):
                continue
            inp = self._inputs_of(clip, side)
            t0 = time.perf_counter()
            pk = np.asarray(plan.part)[frames, k]
            palm = human[frames, pk] @ np.linalg.inv(robot_parts[frames, pk]) @ np.asarray(palm_achieved)[frames, k]
            if side == "left":
                palm = mirror_pose(palm, self.hoi_cfg.hand_mirror)
            T, F = len(inp["L"]), len(frames)
            R_in, o_in = np.empty((T, 3, 3)), np.empty((T, 3))
            R_in[frames], o_in[frames] = palm[:, :3, :3], palm[:, :3, 3]
            data = kp.frame_data(
                inp["L"],
                inp["mesh"],
                inp["poses"],
                inp["parts"],
                inp["fps"],
                palm_frame=(R_in, o_in),
                frames=frames,
                samples=inp["samples"],
                reuse_edges=self._last_edges.get(side),
            )
            data["fr"]["first"][:] = 0.0
            data["fr"]["w_smooth"][:] = st.smooth_weight * (st.reference_fps / inp["fps"]) ** 2
            lo = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_lower)], (F, 1))
            hi = np.tile(np.r_[np.zeros(6), np.asarray(kp.model.q_upper)], (F, 1))
            q_warm = np.concatenate([np.zeros((F, 6)), np.clip(out[frames, k], lo[:, 6:], hi[:, 6:])], 1)
            res = kp.solve_frames(data, lo=lo, hi=hi, q_warm=q_warm, warm=np.ones(F))
            out[frames, k] = res["q"][:, 6:]
            self.last_refit["solve_s"] += time.perf_counter() - t0 - res["compile_s"]
            self.last_refit["compile_s"] += res["compile_s"]
            self.last_refit[side] = {"frames": frames, "palm": palm, "root_offset": res["q"][:, :6]}
        return out

    def hand_depths(
        self, clip: Any, side: str, frames: np.ndarray, palms: np.ndarray, fingers: np.ndarray
    ) -> np.ndarray:
        """``[F]`` deepest penetration (m) into the object, as the solve measures it, of the side's hand with its root
        at ``palms [F, 4, 4]`` (the side's solve scene) and joint angles ``fingers [F, n]`` on the clip frames
        ``frames``."""
        kp, inp, frames = self.retargeter, self._inputs_of(clip, side), np.asarray(frames, np.int64)
        return kp.frame_depths(
            kp.part_planes(inp["parts"], palms[:, :3, :3], palms[:, :3, 3], frames),
            np.concatenate([np.zeros((len(frames), 6)), fingers], 1),
            sum(len(loc) for loc, _ in inp["samples"]),
        )[0]

    @staticmethod
    def _fk_tables(kin: Any) -> dict[str, Any]:
        origin = kin._origin.numpy()
        axis = kin._axis.numpy()
        kind = kin._kind.numpy()
        rev = np.flatnonzero(kind == 1)
        ar, z = axis[rev], np.zeros(len(rev))
        skew_a = np.stack(
            [
                np.stack([z, -ar[:, 2], ar[:, 1]], -1),
                np.stack([ar[:, 2], z, -ar[:, 0]], -1),
                np.stack([-ar[:, 1], ar[:, 0], z], -1),
            ],
            -2,
        )
        return {
            "oR": origin[:, :3, :3],
            "op": origin[:, :3, 3],
            "axis": axis,
            "src": kin._src.numpy(),
            "mult": kin._mult.numpy(),
            "off": kin._offset.numpy(),
            "prow": kin._poly_row.numpy(),
            "psrc": kin._poly_src.numpy(),
            "pcoef": kin._poly_coef.numpy(),
            "rev": rev,
            "aaT": ar[:, :, None] * ar[:, None, :],
            "skew": skew_a,
            "pris": np.flatnonzero(kind == 2),
            "par": kin._parent.numpy().tolist(),
            "bi": kin.link_index[kin.base_link] if kin.base_link != kin.root_link else 0,
        }

    @staticmethod
    def _fk_np(fk: dict[str, Any], theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        B = len(theta)
        J = len(fk["par"])
        qj = theta[:, fk["src"]] * fk["mult"] + fk["off"]
        if len(fk["prow"]):
            x, c = theta[:, fk["psrc"]], fk["pcoef"]
            v = np.broadcast_to(c[:, -1], x.shape).copy()
            for k in range(c.shape[1] - 2, -1, -1):
                v = v * x + c[:, k]
            qj[:, fk["prow"]] = v
        Rl, pl = np.broadcast_to(fk["oR"], (B, J, 3, 3)).copy(), np.broadcast_to(fk["op"], (B, J, 3)).copy()
        if len(rev := fk["rev"]):
            co, si = np.cos(qj[:, rev])[..., None, None], np.sin(qj[:, rev])[..., None, None]
            Rl[:, rev] = fk["oR"][rev] @ (co * np.eye(3) + (1.0 - co) * fk["aaT"] + si * fk["skew"])
        if len(pris := fk["pris"]):
            pl[:, pris] = fk["op"][pris] + (fk["oR"][pris] @ (fk["axis"][pris] * qj[:, pris, None])[..., None])[..., 0]
        Ra, pa = np.empty((B, J + 1, 3, 3)), np.empty((B, J + 1, 3))
        Ra[:, 0], pa[:, 0] = np.eye(3), 0.0
        for j, par in enumerate(fk["par"]):
            Ra[:, j + 1], pa[:, j + 1] = Ra[:, par] @ Rl[:, j], pa[:, par] + (Ra[:, par] @ pl[:, j, :, None])[..., 0]
        if (bi := fk["bi"]) != 0:
            RbT = np.swapaxes(Ra[:, bi], -1, -2)
            pa, Ra = (RbT[:, None] @ (pa - pa[:, bi : bi + 1])[..., None])[..., 0], RbT[:, None] @ Ra
        return Ra, pa

    def _sphere_data(self) -> dict[str, Any]:
        if self._spheres is not None:
            return self._spheres
        from emr import paths

        if (mkey := (self.robot, self.solver.hand_name, str(paths.ASSETS_DIR))) in _SPHERE_MEMO:
            _SPHERE_MEMO.move_to_end(mkey)
            self._spheres = _SPHERE_MEMO[mkey]
            return self._spheres
        import torch
        import yaml

        from emr.robots import RobotHand
        from emr.robots.humanoid import HumanoidConfig, resolve_sphere_source

        data = yaml.load(
            resolve_sphere_source(HumanoidConfig.load(self.robot).sphere_source()).read_text(encoding="utf-8"),
            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
        )
        spheres, meta = data["collision_spheres"], data.get("meta", {}).get("hand_links", {})
        hand = RobotHand.from_config(self.solver.hand_name, dtype=torch.float64)
        kin = hand.kinematics
        out: dict[str, Any] = {"hand": hand, "fk": self._fk_tables(kin)}
        link_names = {"right": list(hand.link_names), "left": list(hand.link_names)}
        if self.hoi_cfg.own_left():
            from emr.robots.urdf_fk import KinematicTree

            left = KinematicTree.from_urdf(
                self.hoi_cfg.hand_urdf_path("left"),
                base_link=kin.base_link,
                dtype=torch.float64,
                coupling=hand.config.joint_coupling,
            )
            if missing := sorted(set(left.joint_names) ^ set(kin.joint_names)):
                raise ValueError(
                    f"{self.robot}: the left hand URDF's actuated joints differ from the right one's: {missing}"
                )
            out["fk_left"] = (
                self._fk_tables(left),
                np.array([list(kin.joint_names).index(n) for n in left.joint_names]),
            )
            link_names["left"] = list(left.link_names)
        for side in SIDES:
            mp = self.hoi_cfg.mount_parent(side)
            n_palm = int(meta.get(mp, {}).get("spheres", 0))
            palm = spheres.get(mp, [])[len(spheres.get(mp, [])) - n_palm :]
            pairs = [
                (i, s["center"], s["radius"])
                for i, n in enumerate(link_names[side])
                for s in spheres.get(self.hoi_cfg.hand_name(n, side), [])
            ]
            out[side] = {
                "palm": np.array([[*s["center"], s["radius"]] for s in palm], np.float64).reshape(-1, 4),
                "link": np.array([p[0] for p in pairs], np.int64),
                "local": np.array([p[1] for p in pairs], np.float64).reshape(-1, 3),
                "radius": np.array([p[2] for p in pairs], np.float64),
                "mount": self.hoi_cfg.mount_transform(side),
            }
        _SPHERE_MEMO[mkey] = self._spheres = out
        if len(_SPHERE_MEMO) > _SPHERE_MEMO_MAX:
            _SPHERE_MEMO.popitem(last=False)
        return out

    def hand_spheres(self, fingers: np.ndarray) -> np.ndarray:
        """``[T, 2, S, 4]`` the hands' collision spheres ``(x, y, z, r)`` in their wrist-yaw (mount-parent) link frames
        at joint angles ``fingers [T, 2, F]``: the palm's, then the hand links'. A side with fewer spheres repeats
        its last one (:meth:`sphere_counts` gives the real counts)."""
        data, fingers = self._sphere_data(), np.asarray(fingers, np.float64)
        T, m_diag = len(fingers), np.diag(self.hoi_cfg.hand_mirror)
        S = max(len(data[s]["palm"]) + len(data[s]["link"]) for s in SIDES)
        out = np.empty((T, 2, S, 4), dtype=np.float64)
        if "fk_left" in data:
            fl, cols = data["fk_left"]
            fk_sides = (self._fk_np(data["fk"], fingers[:, 0]), self._fk_np(fl, fingers[:, 1][:, cols]))
        else:
            Ra, pa = self._fk_np(data["fk"], np.swapaxes(fingers, 0, 1).reshape(2 * T, fingers.shape[2]))
            Ra, pa = Ra.reshape((2, T) + Ra.shape[1:]), pa.reshape((2, T) + pa.shape[1:])
            fk_sides = ((Ra[0], pa[0]), (Ra[1] * np.outer(m_diag, m_diag), pa[1] * m_diag))
        for k, side in enumerate(SIDES):
            d, (Rl, pl) = data[side], fk_sides[k]
            M, lk = d["mount"], d["link"]
            Rw_l = M[:3, :3] @ Rl
            pw_l = (M[:3, :3] @ pl[..., None])[..., 0] + M[:3, 3]
            np_k = len(d["palm"])
            nl_k = len(lk)
            if np_k:
                out[:, k, :np_k] = d["palm"]
            out[:, k, np_k : np_k + nl_k, :3] = np.einsum("tsij,sj->tsi", Rw_l[:, lk], d["local"]) + pw_l[:, lk]
            out[:, k, np_k : np_k + nl_k, 3] = d["radius"]
            if np_k + nl_k < S:
                out[:, k, np_k + nl_k :] = out[:, k, np_k + nl_k - 1 : np_k + nl_k]
        return out

    def sphere_counts(self) -> dict[str, int]:
        """The real sphere count per side of :meth:`hand_spheres` (the rest repeat the last sphere)."""
        data = self._sphere_data()
        return {s: int(len(data[s]["palm"]) + len(data[s]["link"])) for s in SIDES}


__all__ = [
    "DEFAULTS",
    "FAR",
    "HELD",
    "KEYPOINTS_FAST_PRESET",
    "KEYPOINTS_PRESET",
    "KEYPOINTS_PRESETS",
    "NEAR",
    "PARTS_SETTINGS",
    "PRESETS",
    "SIDES",
    "FloatingHand",
    "FloatingHandSolver",
    "HandPlan",
    "HandStage",
    "contacted_part",
    "interpolate",
    "keyframes",
    "parts_setting",
    "sg_filtered",
    "world_q",
    "wrist_angles",
    "wrist_row_planes",
]
