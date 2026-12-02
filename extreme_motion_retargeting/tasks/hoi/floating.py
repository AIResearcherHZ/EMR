"""The floating robot hand of an HOI clip: the dexterous task's solve, one call for every HOI method.

Every HOI method that needs the robot hand relative to the object (``hand_first``, ``decoupled``)
solves it here, so a preset means the same thing in every method and the dexterous task's pipeline is
wired once::

    solver = FloatingHandSolver(object_parts=PARTS, object_parts_arctic=APARTS)
    fh = solver.solve(clip, "right")                     # preset "surface" (the dexterous task's mode)
    fh.fingers, fh.palm_in_part, fh.part_index           # [T, 22], [T, 4, 4], [T]

``preset`` is a frax variant of the hand's dexterous task config, or ``"keypoints"``. ``"surface"`` (this
class's default) is the dexterous task's "Hand mesh + Object mesh" mode (anchors on a keypoint prior, the
anchor depth band, the open object made solid inside, the surface polish;
:mod:`extreme_motion_retargeting.tasks.dexterous.pipeline` does those steps). ``"keypoints"`` is the
dexterous task's "Keypoints + Object mesh" method
(:data:`~extreme_motion_retargeting.tasks.dexterous.pipeline.KEYPOINTS`: the 21 keypoints, the object
mesh and its convex parts; no anchors, no hand mesh, no surface polish; it needs the object's convex
parts; an open object is made solid inside as for ``"surface"``, by
``InteractionMeshSettings.cavity_plug_mm``), the floating hands of the ``hand_first`` HOI method.
``"fast"`` is the hand-mesh-only solve (anchors and object collision only; also the solve without the
object's convex parts). The solve runs with ``score=False`` (no App. G grading) and drops its compiled
programs after each hand (``release=True``: one hand's programs are rebuilt on the next call; set
False to keep them, for the other hand and for later clips whose object has the same number of
parts, and drop them with :meth:`FloatingHandSolver.release_programs`).

The left hand is solved in its mirrored scene (as the dexterous task's bimanual runs); its joint
angles carry over to the left robot hand unchanged, its palm pose is mirrored back into the real
scene (:func:`~extreme_motion_retargeting.tasks.hoi.scene.mirror_pose`).
"""

from __future__ import annotations

import dataclasses

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PRESETS = ("surface", "fast", "keypoints")
KEYPOINTS_PRESET = "keypoints"  # the dexterous task's Keypoints + Object mesh method (pipeline.KEYPOINTS)
PARTS_SETTINGS = ("object_parts", "object_parts_arctic", "object_parts_humoto")


def parts_setting(dataset: str | None, articulated: bool = False) -> str:
    """The method setting that holds the convex-parts folder of a clip's object: ``object_parts`` (GRAB),
    ``object_parts_arctic`` (ARCTIC, one folder per body) or ``object_parts_humoto`` (HUMOTO).

    Parts are looked up by object name and the datasets share names (GRAB and HUMOTO both have a ``mug``),
    so every dataset has its own folder: a HUMOTO clip never reads GRAB's parts, and without its folder the
    clip has no parts (the keypoints / surface presets then stop with an error). ``dataset`` None (an
    episode without the key) keeps the GRAB / ARCTIC choice by ``articulated``; another name is an error."""
    if dataset == "humoto":
        return "object_parts_humoto"
    if dataset not in (None, "grab", "arctic"):
        raise ValueError(f"no convex-parts setting for dataset {dataset!r} (known: grab, arctic, humoto)")
    return "object_parts_arctic" if articulated or dataset == "arctic" else "object_parts"


@dataclass
class FloatingHand:
    """One hand's floating solve on an HOI clip.

    Attributes:
        side: ``"right"`` / ``"left"``.
        preset: the preset solved (a frax variant, or ``"keypoints"``).
        q: ``[T, 6 + n]`` the dexterous solution in that hand's own scene (mirrored for the left):
            palm translation, palm axis-angle, the hand's joints.
        joint_names: the hand's ``n`` joint names (unprefixed; ``HOIRobotConfig.hand_name`` per side).
        fingers: ``[T, n]`` joint angles (= ``q[:, 6:]``).
        palm_world: ``[T, 4, 4]`` the robot palm in the clip's real (human) world.
        part_index: ``[T]`` the contacted object part per frame (the part most of that hand's
            contact anchors touch; frames without anchors: the part nearest to the palm).
        palm_in_part: ``[T, 4, 4]`` the palm in that part's frame (``P_part^-1 palm_world``).
        solve_s, fps: solve-only time of the preset (its keypoint prior included) and frames / solve_s.
        timing, diagnostics: the pipeline's (``MethodRun.info``).
    """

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
    """The floating-hand solve of a robot hand on HOI clips (see the module docstring).

    Args:
        hand: robot hand name (``sharpa_wave``).
        object_parts / object_parts_arctic / object_parts_humoto: folders of convex decompositions of the
            GRAB objects (``<dir>/<object>/``), the ARCTIC objects (``<dir>/<object>/<body>/``) and the
            HUMOTO objects (``<dir>/<object>/``); runtime paths, chosen per clip by :func:`parts_setting`.
            Without the clip's folder the solve is "Hand mesh only" (the per-frame pseudo-object;
            the ``surface`` preset needs the object).
        max_planes: planes per convex part.
        delta_max_mm_with_parts: the objective's hard penetration test with an object; None keeps the
            task config's.
        release: drop the compiled programs after each hand.
        pair_margin_mm / pair_delta_mm: the coupled pass's other hand: its link hulls inflated by
            ``pair_margin_mm`` and its own hard penetration test ``pair_delta_mm`` (emulated: the hulls
            are inflated by a further ``delta_max - pair_delta_mm``, since the objective has one test).
        couple_above_mm: ``couple="auto"`` runs the coupled pass when the independent hands overlap
            deeper than this (the evaluator's hand-hand pairs, on ``robot``).
    """

    def __init__(self, hand: str = "sharpa_wave", *, object_parts: Any = None, object_parts_arctic: Any = None,
                 object_parts_humoto: Any = None, max_planes: int = 32, delta_max_mm_with_parts: float | None = 4.5, release: bool = True,
                 pair_margin_mm: float = 2.0, pair_delta_mm: float = 2.0, couple_above_mm: float = 5.0,
                 robot: str = "unitree_g1_sharpa_wave") -> None:
        self.hand_name = hand
        self.object_parts = object_parts
        self.object_parts_arctic = object_parts_arctic
        self.object_parts_humoto = object_parts_humoto
        self.max_planes = int(max_planes)
        self.delta_max_mm_with_parts = delta_max_mm_with_parts
        self.release = bool(release)
        self.pair_margin_mm, self.pair_delta_mm = float(pair_margin_mm), float(pair_delta_mm)
        self.couple_above_mm, self.robot = float(couple_above_mm), robot
        self._ctx = None
        self.mj_model: Any = None  # a built, unused evaluator model of ``robot`` to take for the overlap check
        self._hand = None
        self._pipe = None
        self._mirror = None

    # ------------------------------------------------------------------ set-up (not timed)
    def _setup(self) -> None:
        if self._pipe is not None:
            return
        import torch

        from extreme_motion_retargeting import params
        from extreme_motion_retargeting.robots import RobotHand
        from extreme_motion_retargeting.tasks.dexterous.bimanual import ROBOT_LOCAL_MIRROR
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
        from extreme_motion_retargeting.tasks.dexterous.pipeline import DexterousPipeline

        self._hand = RobotHand.from_config(self.hand_name, dtype=torch.float32)
        task = load_task_config(params.task_config_path("dexterous", "mano", self.hand_name))
        # The floating hands use their own "surface" preset wrist filter and surface weights, not the dexterous
        # task's: no frame-window filtering (filter_frame_window 0, filter_frame_follow off), surface_wt 40 and
        # surface_wt_bodies -1 (the HOI default preset is "keypoints").
        task = dataclasses.replace(task, frax={
            name: (dataclasses.replace(st, filter_frame_window=0, filter_frame_follow=False, surface_wt=40.0,
                                       surface_wt_bodies=-1.0)
                   if name == "surface" else st) for name, st in task.frax.items()})
        objective = task.objective
        if self.delta_max_mm_with_parts is not None and (self.object_parts or self.object_parts_arctic
                                                       or self.object_parts_humoto):
            objective = objective.replace(delta_max_mm=float(self.delta_max_mm_with_parts))
        self.task, self.objective = task, objective
        self._pipe = DexterousPipeline(self._hand, task, objective=objective, score=False)
        self._mirror = np.asarray(ROBOT_LOCAL_MIRROR[self.hand_name], dtype=np.float64)

    def release_programs(self) -> None:
        """Drop the hand solver's compiled programs now (they are rebuilt by the next solve)."""
        if self._pipe is not None:
            self._pipe.release()

    @property
    def hand(self) -> Any:
        self._setup()
        return self._hand

    @property
    def pipeline(self) -> Any:
        self._setup()
        return self._pipe

    def parts_dir(self, clip: Any, side: str) -> Path | None:
        ep = clip.dexterous[side].episode
        d = getattr(self, parts_setting((ep.meta or {}).get("dataset"), bool(ep.object_bodies)))
        return None if d is None else Path(d)

    def object(self, clip: Any, side: str) -> Any:
        """Convex parts of the clip's object in that hand's (mirrored for the left) scene, or None
        (preprocessing, not solve time)."""
        from extreme_motion_retargeting.tasks.dexterous.pipeline import clip_object

        d = self.parts_dir(clip, side)
        return None if d is None else clip_object(clip.dexterous[side], d, self.max_planes)

    # ------------------------------------------------------------------ solve
    def solve(self, clip: Any, side: str, preset: str = "surface", obj: Any = None) -> FloatingHand:
        """One hand of an :class:`~extreme_motion_retargeting.tasks.hoi.types.HOIInput` clip.
        ``preset``: a frax variant or ``"keypoints"`` (the Keypoints + Object mesh method).
        ``obj``: the hand's :meth:`object` when already built (else built here)."""
        self._setup()
        dex = clip.dexterous[side]
        name = self._pipeline_name(preset)
        if obj is None:
            obj = self.object(clip, side)  # preprocessing (not solve time)
        if obj is None and self._pipe.needs_keypoints([name]):
            raise ValueError(f"floating-hand preset {preset!r} needs the object's convex parts: give object_parts "
                             "(GRAB) / object_parts_arctic (ARCTIC) / object_parts_humoto (HUMOTO), or preset 'fast' "
                             "(Hand mesh only)")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
                run = self._pipe.retarget_clip(dex, name, obj)
        finally:
            if self.release:
                self._pipe.release()
        return self._floating_hand(clip, side, preset, run)

    @staticmethod
    def _pipeline_name(preset: str) -> str:
        """The dexterous pipeline's name of a preset (``"keypoints"`` -> ``KEYPOINTS``)."""
        from extreme_motion_retargeting.tasks.dexterous.pipeline import KEYPOINTS

        return KEYPOINTS if preset == KEYPOINTS_PRESET else preset

    def _floating_hand(self, clip: Any, side: str, preset: str, run: Any, extra: dict | None = None) -> FloatingHand:
        from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose, palm_from_floating

        q = np.asarray(run.q, dtype=np.float64)
        palm = palm_from_floating(q)
        if side == "left":
            palm = mirror_pose(palm, self._mirror)  # the mirrored scene's palm -> the real left palm
        part = contacted_part(clip, side, palm[:, :3, 3])
        P = clip.part_poses()[np.arange(len(q)), part]
        timing = dict(run.info.get("timing", {}))
        solve_s = float(timing.get("solve_s", np.nan))
        return FloatingHand(side=side, preset=preset, q=q, joint_names=list(self._hand.joint_names), fingers=q[:, 6:],
                            palm_world=palm, part_index=part, palm_in_part=np.linalg.inv(P) @ palm, solve_s=solve_s,
                            fps=float(run.fps), timing=timing,
                            diagnostics={**dict(run.info.get("diagnostics", {})),
                                         "feasible_frames": run.info.get("feasible_frames"), **(extra or {})})

    # ------------------------------------------------------------------ both hands
    def solve_pair(self, clip: Any, preset: str = "surface", *, couple: bool | str = "auto") -> dict[str, FloatingHand]:
        """Both hands, each solved on its own; ``couple``: then the coupled second pass (:meth:`couple`);
        ``"auto"`` (default): only when the two hands overlap deeper than ``couple_above_mm``; True:
        always; False: never. Each hand's
        ``diagnostics`` keeps ``hand_hand_max_mm`` (before the pass, and after it when it ran).

        Preset ``"keypoints"`` has no coupled pass (the pass warm-starts through a frax preset's
        keypoint prior and re-runs that preset; running the surface pass instead would change the
        method): with ``couple`` set the overlap is reported and the independent pair returned, with
        ``diagnostics["coupled"] = "not available for keypoints"``."""
        hands = {s: self.solve(clip, s, preset) for s in ("right", "left")}
        if not couple:
            return hands
        before = self.overlap_mm(hands)
        for h in hands.values():
            h.diagnostics["hand_hand_max_mm"] = before
        if preset == KEYPOINTS_PRESET:
            for h in hands.values():
                h.diagnostics["coupled"] = "not available for keypoints"
            return hands
        if couple == "auto" and before <= self.couple_above_mm:
            return hands
        out = self.couple(clip, {s: h.q for s, h in hands.items()}, preset)
        after = self.overlap_mm(out)
        for s, h in out.items():
            h.diagnostics.update(hand_hand_max_mm_independent=before, hand_hand_max_mm=after)
            h.solve_s += hands[s].solve_s  # both passes are this hand's solve
        return out

    def overlap_mm(self, hands: dict[str, FloatingHand]) -> float:
        """The deepest overlap (mm) of two floating hands (:func:`~extreme_motion_retargeting.eval.hoi.floating_hand_overlap`)."""
        from extreme_motion_retargeting.eval.hoi import build_context, floating_hand_overlap

        if self._ctx is None:
            self._ctx = build_context(self.robot, mj=self.mj_model)
        return 1e3 * float(floating_hand_overlap(self._ctx, {s: h.palm_world for s, h in hands.items()},
                                                 {s: h.fingers for s, h in hands.items()}).max())

    def couple(self, clip: Any, q: dict[str, np.ndarray], preset: str = "surface",
               order: tuple[str, ...] = ("right", "left")) -> dict[str, FloatingHand]:
        """The coupled second pass (:meth:`solve_pair` runs it when the hands overlap): each hand of
        ``order`` is solved again with the other hand, fixed at its latest solution, as an obstacle
        (one convex part per link: the hull of its hand-surface samples, moved into this hand's scene), warm-started from its own solution
        ``q[side]`` (``[T, 6 + n]``, the hand's scene; the preset's keypoint prior replaced by it, so
        the separation is solved by the same objective, hard penetration test included). The object,
        its plug for an open object and the surface polish are the preset's. Two independently solved
        hands can overlap on a small object (the hand-hand gate of the evaluator), which no body stage
        can then repair; the solve time of the pass is in ``timing["solve_s"]``."""
        from extreme_motion_retargeting.eval.bench import MethodRun

        self._setup()
        if preset == KEYPOINTS_PRESET:
            raise ValueError("the coupled pass re-runs a frax preset on its keypoint prior: not available for 'keypoints'")
        q = {s: np.asarray(v, dtype=np.float64) for s, v in q.items()}
        out: dict[str, FloatingHand] = {}
        for side in order:
            other = "left" if side == "right" else "right"
            obj, cavity = self._object_with_hand(clip, side, q[other])
            st = self._pipe.settings(preset)
            if st.init_source != "keypoints":
                raise ValueError(f"the coupled pass warm-starts through the keypoint prior: preset {preset!r} has none")
            warm = MethodRun("warm_start", q[side], None, 0.0, 0.0, {"timing": {"solve_s": 0.0}})
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
                    run = self._pipe.run_frax(clip.dexterous[side], preset, obj, prior=warm, cavity=cavity)
            finally:
                if self.release:
                    self._pipe.release()
            out[side] = self._floating_hand(clip, side, preset, run, {"coupled": f"second pass against the {other} hand"})
            q[side] = out[side].q
        return out

    def _object_with_hand(self, clip: Any, side: str, q_other: np.ndarray) -> tuple[Any, Any]:
        """The preset's object of ``side`` (plugged when open) plus the other hand's links at
        ``q_other`` (its own scene), all in ``side``'s scene: ``(ConvexPartsObject, cavity or None)``."""
        import torch
        from scipy.spatial import ConvexHull

        from extreme_motion_retargeting.datasets.grab import MIRROR_X
        from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject, load_object_parts
        from extreme_motion_retargeting.tasks.dexterous.pipeline import cavity_plug
        from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose

        dex = clip.dexterous[side]
        ep = dex.episode
        d = self.parts_dir(clip, side)
        if d is None:
            raise ValueError("the coupled pass needs the object's convex parts")
        if ep.object_bodies:
            bodies = [(load_object_parts(d, f"{ep.meta['object']}/{b.name}"), b.poses) for b in ep.object_bodies]
        else:
            bodies = [(load_object_parts(d, ep.meta["object"]), ep.object_poses)]
        if ep.meta.get("mirrored"):
            bodies = [([p @ MIRROR_X for p in ps], P) for ps, P in bodies]
        cavity = None
        mm = float(self._pipe.settings("surface").cavity_plug_mm)
        if mm >= 0 and not ep.object_bodies:
            pl = cavity_plug(dex, ConvexPartsObject.from_bodies(bodies, max_planes=self.max_planes), mm)
            if pl is not None:
                cavity = pl[1]
                if pl[0] is not None:
                    bodies = [(list(pl[0].parts), ep.object_poses)]
        n_obj = sum(len(ps) for ps, _ in bodies)
        hand = self._hand
        with torch.no_grad():
            L = hand.link_poses(torch.as_tensor(q_other, dtype=hand.dtype)).double().cpu().numpy()  # [T, links, 4, 4]
        local = hand.hand_surface_local.double().cpu().numpy()
        for link, a, b in hand._surface_runs:
            pts = local[a:b]
            if len(pts) < 4:
                continue
            hull = pts[ConvexHull(pts).vertices] @ self._mirror  # the other side's hand: its local mirror
            bodies.append(([hull], mirror_pose(L[:, link], self._mirror)))  # its scene -> this hand's scene
        # every part checked: the other hand can be near the robot hand where the human's is not
        obj = ConvexPartsObject.from_bodies(bodies, max_planes=self.max_planes, near_hand_m=None)
        delta = float(self.objective.delta_max_mm)
        grow = 1e-3 * (self.pair_margin_mm + max(0.0, delta - self.pair_delta_mm))  # the pair's margin and own test
        for k in range(n_obj, obj.num_parts):  # the other hand's parts: planes moved out by ``grow``
            n = obj.planes_per_part[k]
            obj.equations[k, :n, 3] -= grow * np.linalg.norm(obj.equations[k, :n, :3], axis=1)
            obj.plane_widths[k, :n] += grow
            obj.part_radii[k] += grow
        obj.radius += grow
        return obj, cavity


def contacted_part(clip: Any, side: str, palm_pos: np.ndarray) -> np.ndarray:
    """``[T]`` index of the object part a hand touches: per frame the part most of its active contact
    anchors are nearest to (``clip.contacts[side]``, world frame); frames without anchors: the part
    nearest to ``palm_pos`` (``[T, 3]``). A rigid object: all 0."""
    T, parts = len(palm_pos), clip.parts
    if len(parts) == 1:
        return np.zeros(T, dtype=np.int64)
    from scipy.spatial import cKDTree

    trees = [cKDTree(np.asarray(p.vertices, np.float64)) for p in parts]

    def nearest(pts: np.ndarray, t: int) -> np.ndarray:
        d = [tr.query((pts - p.poses[t][:3, 3]) @ p.poses[t][:3, :3])[0] for tr, p in zip(trees, parts)]
        return np.argmin(np.stack(d), axis=0)

    ca = (clip.contacts or {}).get(side)
    c = None if ca is None else np.asarray(ca.c, np.float64)
    act = None if ca is None else np.asarray(ca.active, bool)
    out = np.zeros(T, dtype=np.int64)
    for t in range(T):
        if act is not None and t < len(act) and act[t].any():
            out[t] = np.bincount(nearest(c[t][act[t]], t), minlength=len(parts)).argmax()
        else:
            out[t] = nearest(palm_pos[t:t + 1], t)[0]
    return out


__all__ = ["PARTS_SETTINGS", "PRESETS", "FloatingHand", "FloatingHandSolver", "contacted_part", "parts_setting"]
