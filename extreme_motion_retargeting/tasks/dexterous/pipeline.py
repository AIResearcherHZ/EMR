"""The dexterous methods on one benchmark clip, as one call.

``scripts/retarget/dexterous.py`` and every other caller (the HOI task) run the methods through
:class:`DexterousPipeline`, so a preset means the same thing everywhere::

    pipe = DexterousPipeline(robot)                      # the robot's registered task config
    obj = clip_object(clip, parts_dir)                   # the object's convex parts on the clip's poses
    run = pipe.retarget_clip(clip, "surface", obj)       # MethodRun: q, metrics, info

A frax preset is more than the settings of :class:`FraxRetargeter`: the ``surface`` preset also
needs, per clip, the keypoints + object mesh solve (its start and prior trajectory), the object
with the inside of an open thin-walled shape made solid, the anchors moved into the depth band and
the object's signed-distance grid for the surface polish. :meth:`DexterousPipeline.run_clip` does
these steps; ``FraxRetargeter.retarget`` refuses such a preset when they were not done.

``clip`` is a :class:`extreme_motion_retargeting.eval.bench.BenchClip` (a right-hand episode; a left
hand is loaded mirrored, see :mod:`.bimanual`). Names of what to run: a frax variant of the task
config (``"fast"``, ``"surface"``, ...) or :data:`KEYPOINTS` (the keypoints + object mesh method).
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from extreme_motion_retargeting.eval.bench import BenchClip, MethodRun, evaluate_clip
from extreme_motion_retargeting.eval.metrics import evaluate_trajectory

KEYPOINTS = "interaction_mesh"  # the keypoints + object mesh method (no anchors, no hand mesh)


def clip_object(clip: BenchClip, parts_dir: Any, max_planes: int = 32) -> Any:
    """The clip's object as convex parts on the clip's poses (preprocessing, not solve time): the
    decomposition ``parts_dir/<object>/`` (``parts_dir/<object>/<body>/`` per rigid body of an
    articulated object), mirrored when the episode is a mirrored left hand."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject, load_object_parts

    ep = clip.episode
    parts_dir = Path(parts_dir)
    if ep.object_bodies:  # one decomposition per body, moved by that body
        body_parts = [(load_object_parts(parts_dir, f"{ep.meta['object']}/{b.name}"), b.poses) for b in ep.object_bodies]
    else:
        body_parts = [(load_object_parts(parts_dir, ep.meta["object"]), ep.object_poses)]
    if ep.meta.get("mirrored"):  # the episode's object is mirrored: so are its parts
        body_parts = [([p @ MIRROR_X for p in ps], P) for ps, P in body_parts]
    return ConvexPartsObject.from_bodies(body_parts, max_planes=max_planes)


def cavity_plug(clip: BenchClip, obj: Any, plug_mm: float) -> tuple[Any, tuple[Any, float, dict]] | None:
    """The clip's open object with its inside made solid (``FraxSettings.cavity_plug_mm``):
    ``(ConvexPartsObject with the plug parts or None, (solid, depth in m, report))``; None when the
    object has no cavity-filled solid or is articulated. The solid is the filled solid without the
    pocket the human hand occupies in the cavity. ``obj``: the clip's :func:`clip_object`."""
    from extreme_motion_retargeting.geometry.cavity import hand_free_solid
    from extreme_motion_retargeting.tasks.dexterous.object_parts import (
        ConvexPartsObject, cavity_plug_parts, points_in_object_frame)

    ep = clip.episode
    if clip.penetration_solid is None or ep.object_bodies:
        return None
    solid, pocket = hand_free_solid(clip.penetration_solid, ep.object_mesh,
                                    points_in_object_frame(clip.hand.vertices, ep.object_poses))
    depth = 1e-3 * plug_mm
    plug, report = cavity_plug_parts(solid, depth, max_planes=obj.max_planes)
    plugged = ConvexPartsObject(list(obj.parts) + plug, ep.object_poses, max_planes=obj.max_planes) if plug else None
    return plugged, (solid, depth, {**report, **pocket})


class DexterousPipeline:
    """The dexterous methods of one robot hand, run clip by clip.

    Args:
        robot: :class:`extreme_motion_retargeting.robots.RobotHand` (float32, as the solvers use it).
        task: the task config (:func:`.config.load_task_config`); default: the registered
            ``mano -> robot`` config.
        objective: :class:`.config.SolverConfig` replacing ``task.objective`` (e.g. with overrides).
        sdf_cache_dir: where the objects' signed-distance grids are cached; default: the benchmark
            cache (``<cache>/<grab>/sdf``).
        score: grade every run with the App. G metrics (``MethodRun.metrics``); False leaves them
            None (and skips the raw trajectory's contact rate), for callers that only want ``q``.
        keypoint_settings: :class:`.config.InteractionMeshSettings` of the keypoints + object mesh
            solver (default: its defaults).

    The solvers are built on first use and keep their compiled programs between clips
    (:meth:`release` drops them).
    """

    def __init__(self, robot: Any, task: Any = None, *, objective: Any = None, sdf_cache_dir: Any = None,
                 score: bool = True, keypoint_settings: Any = None) -> None:
        if task is None:
            from extreme_motion_retargeting import params
            from extreme_motion_retargeting.paths import resolve_repo_path
            from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

            name = str(getattr(getattr(robot, "config", None), "name", "sharpa_wave"))
            task = load_task_config(resolve_repo_path(params.task_config_path("dexterous", "mano", name)))
        self.robot = robot
        self.task = task
        self.objective = task.objective if objective is None else objective
        self.sdf_cache_dir = sdf_cache_dir
        self.score = bool(score)
        self.keypoint_settings = keypoint_settings
        self._frax: dict[str, Any] = {}
        self._keypoints: Any = None
        self._body_surface: tuple[Any, Any, Any] | None = None  # (clip, plug mm, value) of the last body_surface

    # ------------------------------------------------------------------ solvers
    def settings(self, variant: str) -> Any:
        return self.task.settings(variant)

    def frax(self, variant: str) -> Any:
        """The :class:`FraxRetargeter` of a variant (built once)."""
        if variant not in self._frax:
            from extreme_motion_retargeting.tasks.dexterous.solver import FraxRetargeter

            self._frax[variant] = FraxRetargeter(self.robot, self.objective, variant=variant,
                                                 settings=self.task.settings(variant))
        return self._frax[variant]

    @property
    def keypoints(self) -> Any:
        """The :class:`InteractionMeshRetargeter` (built once)."""
        if self._keypoints is None:
            from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

            self._keypoints = InteractionMeshRetargeter(self.robot, self.keypoint_settings)
        return self._keypoints

    def needs_keypoints(self, names: Sequence[str]) -> bool:
        """Whether running ``names`` solves the keypoints + object mesh method (itself or as a prior)."""
        return any(n == KEYPOINTS or self.settings(n).init_source == "keypoints" for n in names)

    def release(self) -> None:
        """Drop every compiled program (they are rebuilt on the next clip): frees their memory."""
        for fx in self._frax.values():
            fx.release()
        if self._keypoints is not None:
            self._keypoints.release()

    # ------------------------------------------------------------------ one method on one clip
    def run_keypoints(self, clip: BenchClip, obj: Any, *, score: bool = True) -> MethodRun:
        """The keypoints + object mesh method on one clip: the 21 keypoints, the object mesh (its
        bodies for an articulated object), its convex parts and poses only (no anchors, no hand
        mesh), graded like the frax methods. ``score=False``: no metrics (``metrics`` None), for a
        solve used only as another method's prior."""
        ep = clip.episode
        t0 = time.perf_counter()
        mesh = list(ep.object_bodies) if ep.object_bodies else ep.object_mesh
        res = self.keypoints.retarget(clip.hand.keypoints, mesh, ep.object_poses, obj, fps=clip.hand.fps)
        wall = time.perf_counter() - t0
        info = {"timing": dict(res.timing), "object_info": {"kind": "mesh", "parts": obj.info()},
                "diagnostics": dict(res.diagnostics), "q_raw": res.q_raw, "q_init": res.q}
        return MethodRun(KEYPOINTS, res.q, self._metrics(res.q, clip) if score else None, wall,
                         float(res.timing["fps"]), info)

    def run_frax(self, clip: BenchClip, variant: str, obj: Any = None, *, solver_anchors: Any = None,
                 solver_hand: Any = None, prior: MethodRun | None = None,
                 cavity: tuple[Any, float, dict] | None = None) -> MethodRun:
        """One frax variant on one clip, graded with the App. G metrics (against the clip's anchors).
        ``obj``: the object the solver collides with (None: the anchors' pseudo-object).
        ``solver_hand`` / ``solver_anchors`` replace what the solver sees (e.g. the penetration-
        corrected hand); the grading always uses the clip's own anchors. ``prior``: the keypoints +
        object mesh run of the clip, the solver's reference trajectory when its settings ask for it
        (``FraxSettings.init_source``); its solve time is added to this method's. ``cavity``: the
        ``(solid, depth, report)`` of :func:`cavity_plug` for an open object; the anchor depth band and
        the surface polish then measure depth in that solid as well as in the mesh.

        :meth:`run_clip` prepares ``obj``, ``prior`` and ``cavity`` as the variant's settings ask."""
        fx = self.frax(variant)
        t0 = time.perf_counter()
        st = fx.settings
        if st.init_source == "keypoints" and prior is None:
            raise ValueError(f"frax variant {variant!r} starts from the keypoints + object mesh solve: pass prior "
                             "(DexterousPipeline.run_clip solves it)")
        anchors = clip.anchors if solver_anchors is None else solver_anchors
        clamp = None
        grid = None
        if (st.anchor_max_depth_mm >= 0 or st.surface_iters > 0) and not clip.episode.object_bodies:
            # preprocessing (not solve time): the mesh's distance grid, united with the inside of an open object
            from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

            grid = ObjectSDFGrid.cached(clip.episode.object_mesh, self._sdf_cache())
            if cavity is not None:
                from extreme_motion_retargeting.tasks.dexterous.object_parts import plug_signed_distance

                grid = grid.union(lambda pts: plug_signed_distance(cavity[0], cavity[1], pts))
        if st.anchor_max_depth_mm >= 0 and grid is not None:
            from extreme_motion_retargeting.contact.anchor_depth import clamp_anchor_depth

            anchors, clamp = clamp_anchor_depth(anchors, clip.episode.object_mesh, clip.episode.object_poses,
                                                1e-3 * st.anchor_max_depth_mm, grid=grid,
                                                min_depth_m=1e-3 * st.anchor_min_depth_mm if st.anchor_min_depth_mm >= 0 else None,
                                                pull_m=1e-3 * st.anchor_pull_mm)
        q_init = prior.q if (st.init_source == "keypoints" and prior is not None) else None
        surface = (grid, clip.episode.object_poses) if st.surface_iters > 0 and grid is not None else None
        body_report = None
        if st.surface_iters > 0 and clip.episode.object_bodies:
            surface, body_report = self.body_surface(clip, st)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
            res = fx.retarget(clip.hand if solver_hand is None else solver_hand, anchors, obj, q_init=q_init,
                              surface=surface, prepared=True)
        if q_init is not None:  # the reference solve is part of this method's solve time
            res.timing["prior_solve_s"] = float(prior.info["timing"]["solve_s"])
            res.timing["solve_s"] += res.timing["prior_solve_s"]
            res.timing["fps"] = len(res.q) / res.timing["solve_s"]
        wall = time.perf_counter() - t0
        info = {
            "timing": dict(res.timing),
            "object_info": {k: v for k, v in res.object_info.items() if k != "human_penetration_mm"},
            "human_penetration_mm_max": float(np.max(res.object_info.get("human_penetration_mm", [0.0]))),
            "feasible_frames": float(np.mean([row["feasible"] for row in res.cost_log])),
            "all_rejected_iterations": 0.0,
            "diagnostics": dict(res.diagnostics),
        }
        if self.score:
            raw = evaluate_trajectory(self.robot, res.q_raw, clip.anchors, name=clip.name).summary()
            info["diagnostics"]["contact_rate_raw"] = raw["contact_rate"]
        if clamp is not None:
            info["diagnostics"]["anchor_depth_clamp"] = clamp
        if cavity is not None:
            info["diagnostics"]["cavity_plug"] = cavity[2]
        if body_report is not None:
            info["diagnostics"]["surface_bodies"] = body_report
        return MethodRun(fx.variant, res.q, self._metrics(res.q, clip), wall, float(res.timing["fps"]),
                         {**info, "q_raw": res.q_raw, "q_init": res.q_init})

    def _sdf_cache(self) -> Any:
        if self.sdf_cache_dir is not None:
            return self.sdf_cache_dir
        from extreme_motion_retargeting.eval.grab_bench import default_cache_dir

        return default_cache_dir() / "sdf"

    def body_surface(self, clip: BenchClip, st: Any) -> tuple[tuple[list, list], list[dict]]:
        """The surface polish's object for an articulated clip (preprocessing, not solve time):
        ``([distance grid of each rigid body, body frame], [poses [T, 4, 4] of each body])`` and a
        report per body. With ``st.cavity_plug_mm >= 0`` a body with a cavity-filled solid
        (``clip.penetration_solid``, one per body) is united with that solid less the pocket the
        human hand occupies inside it, from ``cavity_plug_mm`` below its surface: what
        :func:`cavity_plug` gives the polish of a rigid open object. The last clip's result is kept,
        so the variants of one clip share it (the cavity steps take ~15-30 s per body)."""
        from extreme_motion_retargeting.geometry.cavity import hand_free_solid
        from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid
        from extreme_motion_retargeting.tasks.dexterous.object_parts import plug_signed_distance, points_in_object_frame

        plug = float(st.cavity_plug_mm) if st.cavity_plug_mm >= 0 else None
        last = self._body_surface
        if last is not None and last[0] is clip and last[1] == plug:
            return last[2]
        bodies = list(clip.episode.object_bodies)
        solids = clip.penetration_solid
        if not isinstance(solids, (list, tuple)):
            solids = [None] * len(bodies)
        cache = self._sdf_cache()
        grids, report = [], []
        for body, solid in zip(bodies, solids):
            grid = ObjectSDFGrid.cached(body.mesh, cache)
            rep = {"body": body.name, "cavity": False}
            if solid is not None and st.cavity_plug_mm >= 0:
                free, pocket = hand_free_solid(solid, body.mesh, points_in_object_frame(clip.hand.vertices, body.poses))
                depth = 1e-3 * st.cavity_plug_mm
                grid = grid.union(lambda pts, free=free: plug_signed_distance(free, depth, pts))
                rep = {**rep, "cavity": True, **pocket}
            grids.append(grid)
            report.append(rep)
        out = (grids, [np.asarray(b.poses, np.float64) for b in bodies]), report
        self._body_surface = (clip, plug, out)
        return out

    def _metrics(self, q: np.ndarray, clip: BenchClip) -> Any:
        return evaluate_clip(self.robot, q, clip) if self.score else None

    # ------------------------------------------------------------------ a clip
    def run_clip(self, clip: BenchClip, names: Sequence[str], obj: Any = None, *, solver_anchors: Any = None,
                 solver_hand: Any = None) -> dict[str, MethodRun]:
        """Run ``names`` (frax variants and / or :data:`KEYPOINTS`) on one clip, each with everything
        its settings ask for; returns the runs by name.

        ``obj``: the clip's :func:`clip_object` (None: the frax variants collide with the anchors'
        pseudo-object; the keypoints method and a variant on a keypoint prior need it).

        Open thin-walled objects: the variants that ask for it (``FraxSettings.cavity_plug_mm``)
        and the keypoint prior of the first such variant see the object with its cavity plugged;
        the keypoints method itself does when its own settings ask for it
        (``InteractionMeshSettings.cavity_plug_mm``). One keypoints solve serves every variant on a
        keypoint prior, and the keypoints method too when it sees the same object."""
        names = list(names)
        for n in names:
            if n != KEYPOINTS:
                self.settings(n)  # KeyError for an unknown variant, before anything is solved
        if obj is None and self.needs_keypoints(names):
            raise ValueError(f"{[n for n in names if n == KEYPOINTS or self.settings(n).init_source == 'keypoints']} "
                             "need the object's convex parts (clip_object): the keypoints + object mesh solve is the "
                             "method or its reference")
        plugs: dict[float, Any] = {}

        def plugged(name: str):
            mm = float(self.settings(name).cavity_plug_mm if name != KEYPOINTS
                       else self.keypoints.settings.cavity_plug_mm)
            if obj is None or mm < 0:
                return None
            if mm not in plugs:
                plugs[mm] = cavity_plug(clip, obj, mm)
            return plugs[mm]

        def seen(pl: Any) -> Any:  # the object a run collides with: plugged when there is a plug
            return obj if pl is None or pl[0] is None else pl[0]

        prior = prior_obj = kp_plug = kp_obj = None
        if KEYPOINTS in names:
            kp_plug = plugged(KEYPOINTS)
            kp_obj = seen(kp_plug)
        if self.needs_keypoints(names):
            first = next((n for n in names if n != KEYPOINTS and self.settings(n).init_source == "keypoints"), None)
            prior_obj = kp_obj if first is None else seen(plugged(first))
            # graded only when it is also the keypoints method's own run (below); a prior alone is not
            prior = self.run_keypoints(clip, prior_obj, score=KEYPOINTS in names and prior_obj is kp_obj)
        runs: dict[str, MethodRun] = {}
        for n in names:
            if n == KEYPOINTS:  # the keypoints + object mesh method itself
                runs[n] = prior if prior_obj is kp_obj else self.run_keypoints(clip, kp_obj)
                if kp_plug is not None:
                    runs[n].info["diagnostics"]["cavity_plug"] = kp_plug[1][2]
                continue
            pl = plugged(n)
            runs[n] = self.run_frax(clip, n, obj if pl is None or pl[0] is None else pl[0],
                                    solver_anchors=solver_anchors, solver_hand=solver_hand, prior=prior,
                                    cavity=None if pl is None else pl[1])
        return runs

    def retarget_clip(self, clip: BenchClip, name: str, obj: Any = None, *, solver_anchors: Any = None,
                      solver_hand: Any = None) -> MethodRun:
        """One method on one clip (:meth:`run_clip` with a single name): ``MethodRun`` with ``q``
        (``[T, 6 + n]``: root translation, axis-angle, joints), ``metrics``, ``fps`` (frames / solve s)
        and ``info`` (``timing``, ``diagnostics``, ``q_raw``, ``q_init``, ...)."""
        return self.run_clip(clip, [name], obj, solver_anchors=solver_anchors, solver_hand=solver_hand)[name]


def retarget_clip(robot: Any, clip: BenchClip, name: str = "surface", obj: Any = None, *, task: Any = None,
                  objective: Any = None, **kw: Any) -> MethodRun:
    """One method on one clip with a pipeline built for this call (:class:`DexterousPipeline`; keep
    one pipeline instead when solving several clips: it keeps the compiled programs)."""
    return DexterousPipeline(robot, task, objective=objective, **kw).retarget_clip(clip, name, obj)


__all__ = ["KEYPOINTS", "DexterousPipeline", "cavity_plug", "clip_object", "retarget_clip"]
