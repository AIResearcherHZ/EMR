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

import dataclasses
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from extreme_motion_retargeting.eval.bench import BenchClip, MethodRun, evaluate_clip
from extreme_motion_retargeting.eval.metrics import evaluate_trajectory

KEYPOINTS = "interaction_mesh"  # the keypoints + object mesh method (no anchors, no hand mesh)
KEYPOINTS_FAST = "interaction_mesh_fast"
KEYPOINT_METHODS = (KEYPOINTS, KEYPOINTS_FAST)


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
    out = ConvexPartsObject.from_bodies(body_parts, max_planes=max_planes)
    out.body_parts_local = [ps for ps, _ in body_parts]
    return out


def mirror_clip_object(obj_right: Any, clip_left: BenchClip) -> Any:
    """Derive ``clip_left``'s mirrored :class:`ConvexPartsObject` from ``obj_right`` in O(P*H)."""
    from extreme_motion_retargeting.tasks.dexterous.object_parts import mirror_convex_parts_object

    ep = clip_left.episode
    if ep.object_bodies:
        body_parts = getattr(obj_right, "body_parts_local", None)
        if len(ep.object_bodies) == 1:
            poses = np.asarray(ep.object_bodies[0].poses, np.float64)
        elif body_parts is not None and len(body_parts) == len(ep.object_bodies):
            poses = np.concatenate(
                [np.repeat(np.asarray(b.poses, np.float64)[:, None], len(ps), 1)
                 for ps, b in zip(body_parts, ep.object_bodies, strict=True)],
                axis=1,
            )
        else:
            raise ValueError("obj_right lacks body_parts_local matching clip_left.episode.object_bodies")
    else:
        poses = np.asarray(ep.object_poses, np.float64)
    return mirror_convex_parts_object(obj_right, poses)


def object_grid(mesh: Any, cache_dir: Any) -> Any:
    """The object's distance grid for the anchor depth band and the surface polish: the dense 2 mm grid."""
    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    return ObjectSDFGrid.cached(mesh, cache_dir)


def _fast_prep() -> bool:
    from extreme_motion_retargeting.prep import fast_prep

    return fast_prep()


_MEMOS: dict[str, Any] = {}


def _plug_memo() -> Any:
    from extreme_motion_retargeting.prep import Memo

    return _MEMOS.setdefault("plug", Memo(limit=8))


def united(grid: Any, solid: Any, depth: float, object_only: bool) -> Any:
    """``grid`` united with the region of ``solid`` deeper than ``depth`` (the polish's grid of an open
    object). ``object_only``: ``solid`` is the object's own filled solid (no pocket of the clip's hand), so
    with ``EMR_FAST_PREP`` on the result is kept per grid and solid (the same grid, bit for bit)."""
    from extreme_motion_retargeting.prep import Memo
    from extreme_motion_retargeting.tasks.dexterous.object_parts import plug_signed_distance

    def build() -> Any:
        return grid.union(lambda pts: plug_signed_distance(solid, depth, pts))

    if not (object_only and _fast_prep()):
        return build()
    return _MEMOS.setdefault("union", Memo(limit=8)).get_by_identity([grid, solid, depth], build)


def _capsules(robot: Any, q: np.ndarray, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    with torch.no_grad():
        P = robot.link_poses(torch.as_tensor(np.asarray(q), dtype=robot.dtype)).double().cpu().numpy()
    T = P[:, robot.capsule_link_index.cpu().numpy()]
    a = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p0.double().cpu().numpy()) + T[..., :3, 3]
    b = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p1.double().cpu().numpy()) + T[..., :3, 3]
    return (a @ MIRROR_X, b @ MIRROR_X) if mirror else (a, b)


def other_hand_capsules(robot: Any, q_other: np.ndarray, q_own: np.ndarray, margin_mm: float, weight: float) -> dict:
    """The other hand of a two-hand clip for :meth:`DexterousPipeline.run_pair`, in this hand's scene: its
    collision capsules per frame (the other robot hand at ``q_other`` reflected by ``MIRROR_X``: each hand is
    solved in its own scene, the left one mirrored) and the rows' weight.

    The margin and the current overlap are split half / half: capsule ``j`` of the other hand is grown by
    ``margin / 2 - overlap_j / 2``, where ``overlap_j`` is its deepest overlap with this hand's capsules at
    ``q_own`` (the previous round). Each hand then stops at the middle of the overlap plus half the margin,
    so after a round the two are about ``margin`` apart and neither solve depends on the other's order (a
    hand kept out of the other's whole previous volume would only trade places with it). The solver adds one
    row per own capsule, ``weight x (-gap)`` while its gap to the nearest grown capsule is negative (no active
    rows where the hands are apart)."""
    from extreme_motion_retargeting.tasks.dexterous.bimanual import _segment_distance

    a, b = _capsules(robot, q_other, True)
    oa, ob = _capsules(robot, q_own, False)
    r = robot.capsule_radius.double().cpu().numpy()
    d = _segment_distance(oa[:, :, None], ob[:, :, None], a[:, None], b[:, None]) - r[:, None] - r[None, :]  # [T, own, other]
    over = np.maximum(-d, 0.0).max(1)  # [T, other] (m)
    r_eff = np.maximum(r[None] + 0.5e-3 * float(margin_mm) - 0.5 * over, 0.0)
    return {"p0": a, "p1": b, "r": r_eff, "w": float(weight), "margin_mm": 0.0}


def cavity_plug(clip: BenchClip, obj: Any, plug_mm: float) -> tuple[Any, tuple[Any, float, dict]] | None:
    """The clip's open object with its inside made solid (``FraxSettings.cavity_plug_mm``):
    ``(ConvexPartsObject with the plug parts or None, (solid, depth in m, report))``; None when the
    object has no cavity-filled solid or is articulated. The solid is the filled solid without the
    pocket the human hand occupies in the cavity. ``obj``: the clip's :func:`clip_object`."""
    from extreme_motion_retargeting.geometry.cavity import hand_free_solid
    from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject, cavity_plug_parts

    ep = clip.episode
    if clip.penetration_solid is None or ep.object_bodies:
        return None
    solid, pocket = hand_free_solid(clip.penetration_solid, ep.object_mesh, clip.hand.vertices,
                                    object_poses=ep.object_poses)
    depth = 1e-3 * plug_mm
    if solid is clip.penetration_solid and _fast_prep():
        plug, report = _plug_memo().get_by_identity(
            [solid, depth, obj.max_planes], lambda: cavity_plug_parts(solid, depth, max_planes=obj.max_planes))
    else:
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
        self._keypoints_variants: dict[Any, Any] = {}
        from collections import OrderedDict

        self._body_surface: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.score_seconds = 0.0  # time spent grading (App. G metrics) so far: not part of the retargeting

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

    def _keypoints_for(self, variant: str | None) -> Any:
        """Keypoint retargeter for ``variant``'s prior (honouring opt-in convex-hull / part overrides when
        ``self.keypoint_settings`` was not fixed by the caller)."""
        if self.keypoint_settings is not None or variant is None or variant == KEYPOINTS:
            return self.keypoints
        st = self.settings(variant)
        kp_geom = st.keypoint_collision_geometry or st.collision_geometry
        if kp_geom == "surface" and st.keypoint_parts_per_link <= 0 and st.keypoint_row_penalty <= 0:
            return self.keypoints
        from dataclasses import replace

        from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings
        from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

        kw: dict[str, Any] = {}
        if kp_geom != "surface":
            kw["collision_geometry"] = kp_geom
        if st.keypoint_parts_per_link > 0:
            kw["parts_per_link"] = int(st.keypoint_parts_per_link)
        if st.keypoint_row_penalty > 0:
            kw["row_penalty"] = float(st.keypoint_row_penalty)
        kp_st = replace(InteractionMeshSettings(), **kw)
        if kp_st not in self._keypoints_variants:
            self._keypoints_variants[kp_st] = InteractionMeshRetargeter(self.robot, kp_st)
        return self._keypoints_variants[kp_st]

    def needs_keypoints(self, names: Sequence[str]) -> bool:
        """Whether running ``names`` solves the keypoints + object mesh method (itself or as a prior)."""
        return any(n in KEYPOINT_METHODS or self.settings(n).init_source == "keypoints" for n in names)

    def release(self) -> None:
        """Drop every compiled program (they are rebuilt on the next clip): frees their memory."""
        for fx in self._frax.values():
            fx.release()
        if self._keypoints is not None:
            self._keypoints.release()
        for kp in self._keypoints_variants.values():
            kp.release()

    # ------------------------------------------------------------------ one method on one clip
    def run_keypoints(self, clip: BenchClip, obj: Any, *, score: bool = True, solver: Any = None,
                      settings: Any = None, method_name: str = KEYPOINTS) -> MethodRun:
        """The keypoints + object mesh method on one clip: the 21 keypoints, the object mesh (its
        bodies for an articulated object), its convex parts and poses only (no anchors, no hand
        mesh), graded like the frax methods. ``score=False``: no metrics (``metrics`` None), for a
        solve used only as another method's prior."""
        ep = clip.episode
        t0 = time.perf_counter()
        mesh = list(ep.object_bodies) if ep.object_bodies else ep.object_mesh
        kp_solver = self.keypoints if solver is None else solver
        kw: dict[str, Any] = {} if settings is None else {"settings": settings}
        if getattr(clip, "anchors", None) is not None:
            kw["contact_mask"] = np.asarray(clip.anchors.active, dtype=bool).any(axis=1)
        kw["hand"] = clip.hand
        res = kp_solver.retarget(clip.hand.keypoints, mesh, ep.object_poses, obj, fps=clip.hand.fps, **kw)
        wall = time.perf_counter() - t0
        info = {"timing": dict(res.timing), "object_info": {"kind": "mesh", "parts": obj.info()},
                "diagnostics": dict(res.diagnostics), "q_raw": res.q_raw,
                # the start a frax variant on this prior takes: the filtered solve before its joint-limit clip (the
                # frax solve bounds its joints itself; the clip changes only this method's own output)
                "q_init": res.q if res.q_filtered is None else res.q_filtered}
        return MethodRun(method_name, res.q, self._metrics(res.q, clip) if score else None, wall,
                         float(res.timing["fps"]), info)

    def run_frax(self, clip: BenchClip, variant: str, obj: Any = None, *, solver_anchors: Any = None,
                 solver_hand: Any = None, prior: MethodRun | None = None,
                 cavity: tuple[Any, float, dict] | None = None, other_hand: dict | None = None,
                 keep_state: bool = False, resume: dict | None = None, window: np.ndarray | None = None,
                 window_opts: dict | None = None, raw_obj: Any = None) -> MethodRun:
        """One frax variant on one clip, graded with the App. G metrics (against the clip's anchors).
        ``obj``: the object the solver collides with (None: the anchors' pseudo-object).
        ``solver_hand`` / ``solver_anchors`` replace what the solver sees (e.g. the penetration-
        corrected hand); the grading always uses the clip's own anchors. ``prior``: the keypoints +
        object mesh run of the clip, the solver's reference trajectory when its settings ask for it
        (``FraxSettings.init_source``); its solve time is added to this method's. ``cavity``: the
        ``(solid, depth, report)`` of :func:`cavity_plug` for an open object; the anchor depth band and
        the surface polish then measure depth in that solid as well as in the mesh.

        :meth:`run_clip` prepares ``obj``, ``prior`` and ``cavity`` as the variant's settings ask.
        ``keep_state`` / ``resume`` / ``window`` / ``window_opts``: the windowed re-solve of
        :meth:`FraxRetargeter.retarget` (the state is kept in ``info["_state"]``, not saved)."""
        fx = self.frax(variant)
        t0 = time.perf_counter()
        st = fx.settings
        if st.init_source == "keypoints" and prior is None:
            raise ValueError(f"frax variant {variant!r} starts from the keypoints + object mesh solve: pass prior "
                             "(DexterousPipeline.run_clip solves it)")
        anchors = clip.anchors if solver_anchors is None else solver_anchors
        base_obj = obj if raw_obj is None else raw_obj
        anc_geom = st.anchor_geometry or st.surface_geometry
        if st.surface_geometry not in ("mesh", "parts") or anc_geom not in ("mesh", "parts"):
            raise ValueError(f"surface_geometry / anchor_geometry must be 'mesh' or 'parts', got {st.surface_geometry!r} / {anc_geom!r}")
        has_parts = base_obj is not None and hasattr(base_obj, "parts")
        clamp = None
        grid = None
        anc_grid = None
        if (st.anchor_max_depth_mm >= 0 or st.surface_iters > 0) and not clip.episode.object_bodies:
            # preprocessing (not solve time): the mesh's (or convex parts') distance grid, united with the inside of an open object
            def _make_grid(geom_kind: str) -> Any:
                if geom_kind == "parts" and has_parts:
                    from extreme_motion_retargeting.tasks.dexterous.parts_collision import parts_sdf_grid

                    g = parts_sdf_grid(base_obj.parts, self._sdf_cache())
                else:
                    g = object_grid(clip.episode.object_mesh, self._sdf_cache())
                if cavity is not None:
                    g = united(g, cavity[0], cavity[1], cavity[0] is clip.penetration_solid)
                return g

            if st.surface_iters > 0:
                grid = _make_grid(st.surface_geometry)
            if st.anchor_max_depth_mm >= 0:
                anc_grid = grid if (grid is not None and anc_geom == st.surface_geometry) else _make_grid(anc_geom)
        if st.anchor_max_depth_mm >= 0 and anc_grid is not None:
            from extreme_motion_retargeting.contact.anchor_depth import clamp_anchor_depth

            anchors, clamp = clamp_anchor_depth(anchors, clip.episode.object_mesh, clip.episode.object_poses,
                                                1e-3 * st.anchor_max_depth_mm, grid=anc_grid,
                                                min_depth_m=1e-3 * st.anchor_min_depth_mm if st.anchor_min_depth_mm >= 0 else None,
                                                pull_m=1e-3 * st.anchor_pull_mm)
        if st.anchor_max_depth_mm >= 0 and clip.episode.object_bodies and getattr(st, "anchor_band_bodies", False):
            # an articulated object: the band in the union of its bodies (the polish's grids, cavities included)
            from dataclasses import replace as _dc_replace

            from extreme_motion_retargeting.contact.anchor_depth import clamp_anchor_depth_bodies

            st_anc = st if anc_geom == st.surface_geometry else _dc_replace(st, surface_geometry=anc_geom)
            (grids, body_poses), _ = self.body_surface(clip, st_anc, obj=base_obj)
            anchors, clamp = clamp_anchor_depth_bodies(
                anchors, grids, body_poses, 1e-3 * st.anchor_max_depth_mm,
                min_depth_m=1e-3 * st.anchor_min_depth_mm if st.anchor_min_depth_mm >= 0 else None,
                pull_m=1e-3 * st.anchor_pull_mm)
        q_init = prior.info.get("q_init", prior.q) if (st.init_source == "keypoints" and prior is not None) else None
        surface = (grid, clip.episode.object_poses) if st.surface_iters > 0 and grid is not None else None
        body_report = None
        if st.surface_iters > 0 and clip.episode.object_bodies:
            surface, body_report = self.body_surface(clip, st, obj=base_obj)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
            res = fx.retarget(clip.hand if solver_hand is None else solver_hand, anchors, obj, q_init=q_init,
                              surface=surface, prepared=True, other_hand=other_hand, keep_state=keep_state,
                              resume=resume, window=window, window_opts=window_opts, project_object=base_obj)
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
            ts = time.perf_counter()
            raw = evaluate_trajectory(self.robot, res.q_raw, clip.anchors, name=clip.name).summary()
            self.score_seconds += time.perf_counter() - ts
            info["diagnostics"]["contact_rate_raw"] = raw["contact_rate"]
        if clamp is not None:
            info["diagnostics"]["anchor_depth_clamp"] = clamp
        if cavity is not None:
            info["diagnostics"]["cavity_plug"] = cavity[2]
        if body_report is not None:
            info["diagnostics"]["surface_bodies"] = body_report
        if keep_state:
            info["_state"] = res.state
        return MethodRun(fx.variant, res.q, self._metrics(res.q, clip), wall, float(res.timing["fps"]),
                         {**info, "q_raw": res.q_raw, "q_init": res.q_init})

    def _sdf_cache(self) -> Any:
        if self.sdf_cache_dir is not None:
            return self.sdf_cache_dir
        from extreme_motion_retargeting.eval.grab_bench import default_cache_dir

        return default_cache_dir() / "sdf"

    def body_surface(self, clip: BenchClip, st: Any, obj: Any = None) -> tuple[tuple[list, list], list[dict]]:
        """The surface polish's object for an articulated clip (preprocessing, not solve time):
        ``([distance grid of each rigid body, body frame], [poses [T, 4, 4] of each body])`` and a
        report per body. With ``st.cavity_plug_mm >= 0`` a body with a cavity-filled solid
        (``clip.penetration_solid``, one per body) is united with that solid less the pocket the
        human hand occupies inside it, from ``cavity_plug_mm`` below its surface: what
        :func:`cavity_plug` gives the polish of a rigid open object. The last clip's result is kept,
        so the variants of one clip share it (the cavity steps take ~15-30 s per body)."""
        from extreme_motion_retargeting.geometry.cavity import hand_free_solid

        plug = float(st.cavity_plug_mm) if st.cavity_plug_mm >= 0 else None
        body_parts = getattr(obj, "body_parts_local", None)
        use_parts = getattr(st, "surface_geometry", "mesh") == "parts" and body_parts is not None
        geom_key = "parts" if use_parts else "mesh"
        bs_key = (id(clip), plug, geom_key)
        cached = self._body_surface.get(bs_key)
        if cached is not None and cached[0] is clip:
            self._body_surface.move_to_end(bs_key)
            return cached[1]
        bodies = list(clip.episode.object_bodies)
        if _fast_prep():  # room for every body's grid / shell / union, both hands of a two-hand clip
            from extreme_motion_retargeting.prep import reserve

            reserve(2 * len(bodies) + 2)
        solids = clip.penetration_solid
        if not isinstance(solids, (list, tuple)):
            solids = [None] * len(bodies)
        cache = self._sdf_cache()
        grids, report = [], []
        for idx_b, (body, solid) in enumerate(zip(bodies, solids, strict=True)):
            if use_parts and idx_b < len(body_parts):
                from extreme_motion_retargeting.tasks.dexterous.parts_collision import parts_sdf_grid

                grid = parts_sdf_grid(body_parts[idx_b], cache)
            else:
                grid = object_grid(body.mesh, cache)
            rep = {"body": body.name, "cavity": False, "geometry": geom_key}
            if solid is not None and st.cavity_plug_mm >= 0:
                free, pocket = hand_free_solid(solid, body.mesh, clip.hand.vertices, object_poses=body.poses)
                depth = 1e-3 * st.cavity_plug_mm
                grid = united(grid, free, depth, free is solid)
                rep = {**rep, "cavity": True, **pocket}
            grids.append(grid)
            report.append(rep)
        out = (grids, [np.asarray(b.poses, np.float64) for b in bodies]), report
        self._body_surface[bs_key] = (clip, out)
        if len(self._body_surface) > 16:
            self._body_surface.popitem(last=False)
        return out

    def _metrics(self, q: np.ndarray, clip: BenchClip) -> Any:
        if not self.score:
            return None
        ts = time.perf_counter()
        out = evaluate_clip(self.robot, q, clip)
        self.score_seconds += time.perf_counter() - ts
        return out

    # ------------------------------------------------------------------ a clip
    def run_clip(self, clip: BenchClip, names: Sequence[str], obj: Any = None, *, solver_anchors: Any = None,
                 solver_hand: Any = None, other_hand: dict | None = None,
                 prior: MethodRun | None = None, other_hand_names: Sequence[str] | None = None,
                 keep_state: bool = False, resume: dict | None = None, window: np.ndarray | None = None,
                 window_opts: dict | None = None) -> dict[str, MethodRun]:
        """Run ``names`` (frax variants and / or :data:`KEYPOINTS`) on one clip, each with everything
        its settings ask for; returns the runs by name.

        ``obj``: the clip's :func:`clip_object` (None: the frax variants collide with the anchors'
        pseudo-object; the keypoints method and a variant on a keypoint prior need it).

        Open thin-walled objects: the variants that ask for it (``FraxSettings.cavity_plug_mm``)
        and the keypoint prior of the first such variant see the object with its cavity plugged;
        the keypoints method itself does when its own settings ask for it
        (``InteractionMeshSettings.cavity_plug_mm``). One keypoints solve serves every variant on a
        keypoint prior, and the keypoints method too when it sees the same object.

        ``other_hand`` (two-hand clips, :meth:`run_pair`): the other hand's capsules (:func:`other_hand_capsules`)
        that the frax variants keep clear of; ``prior``: a keypoints run of this clip to reuse instead of
        solving it again. The keypoints solve of the last call is kept in
        ``last_prior``. ``other_hand_names``: the frax variants that see ``other_hand`` (default all);
        ``keep_state`` / ``resume`` (by variant) / ``window`` / ``window_opts``: see :meth:`run_frax`."""
        names = list(names)
        for n in names:
            if n not in KEYPOINT_METHODS:
                self.settings(n)
        if obj is None and self.needs_keypoints(names):
            raise ValueError(f"{[n for n in names if n in KEYPOINT_METHODS or self.settings(n).init_source == 'keypoints']} "
                             "need the object's convex parts (clip_object): the keypoints + object mesh solve is the "
                             "method or its reference")
        plugs: dict[float, Any] = {}

        def plugged(name: str):
            if name == KEYPOINTS:
                mm = float(self.keypoints.settings.cavity_plug_mm)
            elif name == KEYPOINTS_FAST:
                from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings

                mm = float(InteractionMeshSettings.fast().cavity_plug_mm)
            else:
                mm = float(self.settings(name).cavity_plug_mm)
            if obj is None or mm < 0:
                return None
            if mm not in plugs:
                plugs[mm] = cavity_plug(clip, obj, mm)
            return plugs[mm]

        def seen(pl: Any) -> Any:
            return obj if pl is None or pl[0] is None else pl[0]

        prior_obj = kp_plug = kp_obj = prior_solver = None
        if KEYPOINTS in names:
            kp_plug = plugged(KEYPOINTS)
            kp_obj = seen(kp_plug)
        need_prior = any(n == KEYPOINTS or (n not in KEYPOINT_METHODS and self.settings(n).init_source == "keypoints")
                         for n in names)
        if need_prior:
            first = next((n for n in names if n not in KEYPOINT_METHODS and self.settings(n).init_source == "keypoints"), None)
            prior_obj = kp_obj if first is None else seen(plugged(first))
            prior_solver = self._keypoints_for(first)
            same_kp = KEYPOINTS in names and prior_obj is kp_obj and prior_solver is self.keypoints
            if prior is None:
                if prior_solver is self.keypoints:
                    prior = self.run_keypoints(clip, prior_obj, score=same_kp)
                else:
                    prior = self.run_keypoints(clip, prior_obj, score=same_kp, solver=prior_solver)
        self.last_prior = prior
        runs: dict[str, MethodRun] = {}
        for n in names:
            if n == KEYPOINTS:
                runs[n] = (
                    prior if (prior_obj is kp_obj and prior_solver is self.keypoints) else self.run_keypoints(clip, kp_obj)
                )
                if kp_plug is not None:
                    runs[n].info["diagnostics"]["cavity_plug"] = kp_plug[1][2]
                continue
            if n == KEYPOINTS_FAST:
                from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings

                fast_plug = plugged(KEYPOINTS_FAST)
                runs[n] = self.run_keypoints(
                    clip, seen(fast_plug), score=self.score, settings=InteractionMeshSettings.fast(),
                    method_name=KEYPOINTS_FAST,
                )
                if fast_plug is not None:
                    runs[n].info["diagnostics"]["cavity_plug"] = fast_plug[1][2]
                continue
            pl = plugged(n)
            seen_obj = obj if pl is None or pl[0] is None else pl[0]
            oh = other_hand if (other_hand_names is None or n in other_hand_names) else None
            rs = None if resume is None else resume.get(n)
            runs[n] = self.run_frax(clip, n, seen_obj, other_hand=oh,
                                    solver_anchors=solver_anchors, solver_hand=solver_hand, prior=prior,
                                    cavity=None if pl is None else pl[1], keep_state=keep_state, resume=rs,
                                    window=None if rs is None else window, window_opts=window_opts, raw_obj=obj)
        return runs

    def run_pair(self, clip_r: BenchClip, clip_l: BenchClip, names: Sequence[str], obj_r: Any, obj_l: Any, *,
                 rounds: int = 2, margin_mm: float = 2.0, weight: float = 100.0,
                 pair: Sequence[str] | None = None, window: bool = True, window_pad: int = 2,
                 window_slack_mm: float = 1.0, window_opts: dict | None = None,
                 shared_program: bool = True,
                 separate_mm: float | None = 0.5) -> tuple[dict[str, MethodRun], dict[str, MethodRun], dict]:
        """Both hands of a two-hand clip (``clip_l``: the left hand loaded mirrored) with the alternating
        symmetric solve: round 0 solves each hand alone (:meth:`run_clip`); each of ``rounds`` further rounds
        solves every hand again against the other hand's result of the previous round: rows between its
        collision capsules and the other hand's, each hand taking half of the margin and half of the previous
        overlap (:func:`other_hand_capsules`; the two solves of a round are independent and either order
        gives the same result). Frames where the
        hands are apart get no active rows. The keypoint prior is solved once (round 0). Returns the last
        round's runs of both hands (their solve time summed over the rounds) and a report (``rounds_done`` per
        paired method). ``pair``: the methods that get the extra rounds (default every frax method); the others
        keep their round-0 result, so a method's result does not depend on which methods run with it. Each
        method's rounds stop early once its hands are at least ``margin_mm`` apart on every frame (no row
        would act).

        ``window``: each extra round solves again only the frames where the previous round's hands are closer
        than ``margin_mm + window_slack_mm`` (and ``window_pad`` frames before each), resumed from the previous
        round's state, until the new solution is back on the previous one (:func:`.solver.solve_window`,
        ``window_opts``); the filter and the smoothing still see the whole clip. ``shared_program``: round 0 of
        the paired methods already carries the (empty) other-hand rows, so the rounds reuse its compiled
        programs instead of compiling a second set. Both are on by default (results within noise of
        whole-clip rounds, faster); with ``window=False`` every round solves the whole clip again, and with
        ``shared_program=False`` round 0 has no other-hand rows and the rounds compile their own programs. A
        method with the polish pass (``FraxSettings.polish``, e.g. ``fast``) cannot resume a window, so its
        rounds always solve the whole clip again.

        ``separate_mm``: every method (the keypoint ones included, which get no rounds) whose hands still
        overlap on some frame after the rounds has its two bases moved apart there until they are
        ``separate_mm`` apart (:func:`.bimanual.separate_hands`: wrist translations only, ramped over the
        neighbouring frames), and is graded again; its report is ``diagnostics["hand_separation"]``. None
        leaves the overlap."""
        names = list(names)
        frax = [n for n in names if n not in KEYPOINT_METHODS and (pair is None or n in pair)]
        # the methods whose rounds re-solve a window (a polish pass has no resumable state)
        windowed = {n for n in frax if window and not self.settings(n).polish}
        oh0 = {}
        if shared_program and frax and int(rounds) > 0:  # far-away capsules of zero radius: no row ever acts
            C = int(self.robot.capsule_radius.shape[0])
            for clip, k in ((clip_r, "r"), (clip_l, "l")):
                far = np.full((clip.num_frames, C, 3), 1e3)
                oh0[k] = {"p0": far, "p1": far, "r": np.zeros((clip.num_frames, C)), "w": float(weight),
                          "margin_mm": 0.0}
        keep = bool(windowed) and int(rounds) > 0
        runs_r = self.run_clip(clip_r, names, obj_r, other_hand=oh0.get("r"), other_hand_names=frax, keep_state=keep)
        prior_r = self.last_prior
        runs_l = self.run_clip(clip_l, names, obj_l, other_hand=oh0.get("l"), other_hand_names=frax, keep_state=keep)
        prior_l = self.last_prior
        solve = {n: [runs_r[n].info["timing"]["solve_s"], runs_l[n].info["timing"]["solve_s"]] for n in frax}
        report = {"rounds": int(rounds), "margin_mm": float(margin_mm), "weight": float(weight), "rounds_done": {}}
        if windowed:
            report.update(window=True, window_pad=int(window_pad), window_slack_mm=float(window_slack_mm))
        if shared_program:
            report["shared_program"] = True
        wrep: dict[str, list] = {}
        from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm

        for n in frax:
            done = 0
            wrep[n] = []
            win_n = n in windowed
            # run_frax adds the keypoint prior's solve time to a method that starts from it (every round)
            kp_init = self.settings(n).init_source == "keypoints"
            for _ in range(int(rounds)):
                gap = hand_gap_mm(self.robot, runs_r[n].q, runs_l[n].q)
                # hands at least the margin apart on every frame: no row would act, the round would change nothing
                if float(gap.min()) >= margin_mm:
                    break
                done += 1
                oh_r = other_hand_capsules(self.robot, runs_l[n].q, runs_r[n].q, margin_mm, weight)
                oh_l = other_hand_capsules(self.robot, runs_r[n].q, runs_l[n].q, margin_mm, weight)
                kw: dict[str, Any] = {}
                if win_n:
                    win = gap < margin_mm + window_slack_mm
                    core = win.copy()
                    for k in range(1, int(window_pad) + 1):
                        win[:-k] |= core[k:]
                    kw = dict(keep_state=True, window=win, window_opts=window_opts)
                new_r = self.run_clip(clip_r, [n], obj_r, other_hand=oh_r, prior=prior_r,
                                      resume={n: runs_r[n].info["_state"]} if win_n else None, **kw)[n]
                new_l = self.run_clip(clip_l, [n], obj_l, other_hand=oh_l, prior=prior_l,
                                      resume={n: runs_l[n].info["_state"]} if win_n else None, **kw)[n]
                if win_n:
                    edges = np.flatnonzero(np.diff(np.r_[0, win.astype(np.int8), 0]))
                    wrep[n].append({"window_frames": int(win.sum()), "ranges": edges.reshape(-1, 2).tolist(),
                                    "right": new_r.info["timing"].get("window"), "left": new_l.info["timing"].get("window")})
                solve[n][0] += new_r.info["timing"]["solve_s"] - (prior_r.info["timing"]["solve_s"]
                                                                  if kp_init and prior_r else 0.0)
                solve[n][1] += new_l.info["timing"]["solve_s"] - (prior_l.info["timing"]["solve_s"]
                                                                  if kp_init and prior_l else 0.0)
                runs_r = {**runs_r, n: new_r}
                runs_l = {**runs_l, n: new_l}
            report["rounds_done"][n] = done
        for n in frax:  # the solve time of every round (the prior's once)
            for runs, k in ((runs_r, 0), (runs_l, 1)):
                t = runs[n].info["timing"]
                t["solve_s_last_round"] = t["solve_s"]
                t["solve_s"] = solve[n][k]
                t["fps"] = len(runs[n].q) / t["solve_s"]
                runs[n].fps = t["fps"]
                rep = {**report, "rounds_done": report["rounds_done"][n]}
                if n in windowed:
                    rep["window_rounds"] = wrep[n]
                elif windowed:  # this method's rounds solve the whole clip (polish pass)
                    rep = {k: v for k, v in rep.items() if k not in ("window", "window_pad", "window_slack_mm")}
                runs[n].info["diagnostics"]["pair_solve"] = rep
        if separate_mm is not None:
            from extreme_motion_retargeting.tasks.dexterous.bimanual import separate_hands

            report["separate_mm"] = float(separate_mm)
            for n in names:
                if float(hand_gap_mm(self.robot, runs_r[n].q, runs_l[n].q).min()) >= 0.0:
                    continue
                ts = time.perf_counter()
                q_r, q_l, srep = separate_hands(self.robot, runs_r[n].q, runs_l[n].q, separate_mm)
                sep_s = time.perf_counter() - ts
                for runs, q_new, clip in ((runs_r, q_r, clip_r), (runs_l, q_l, clip_l)):
                    r = runs[n]
                    r.info.setdefault("diagnostics", {})["hand_separation"] = srep
                    t = r.info["timing"]
                    t["separate_s"] = sep_s
                    t["solve_s"] += sep_s
                    t["fps"] = len(q_new) / t["solve_s"]
                    runs[n] = dataclasses.replace(r, q=q_new, metrics=self._metrics(q_new, clip), fps=t["fps"])
        for runs in (runs_r, runs_l):  # the solve state is not part of the result
            for r in runs.values():
                r.info.pop("_state", None)
        return runs_r, runs_l, report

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


__all__ = ["KEYPOINTS", "KEYPOINTS_FAST", "DexterousPipeline", "cavity_plug", "clip_object",
           "mirror_clip_object", "retarget_clip"]
