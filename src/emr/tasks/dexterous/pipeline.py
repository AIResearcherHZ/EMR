"""The dexterous methods on one benchmark clip, as one call."""

from __future__ import annotations

import dataclasses
import hashlib
import time
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emr.eval.bench import BenchClip, MethodRun, evaluate_clip
from emr.eval.metrics import evaluate_trajectory

KEYPOINTS, KEYPOINTS_FAST = "interaction_mesh", "interaction_mesh_fast"
KEYPOINT_METHODS = (KEYPOINTS, KEYPOINTS_FAST)
_MEMOS: dict[str, Any] = {}


def _memo(name: str) -> Any:
    from emr.prep import Memo

    return _MEMOS.setdefault(name, Memo(limit=4))


def _lru_ref(od: OrderedDict, key: Any, refs: tuple, build: Any, limit: int = 2) -> Any:
    if (hit := od.get(key)) is not None and all(a is b for a, b in zip(hit[0], refs, strict=True)):
        od.move_to_end(key)
        return hit[1]
    val = build()
    od[key] = (refs, val)
    while len(od) > limit:
        od.popitem(last=False)
    return val


def clip_object(clip: BenchClip, parts_dir: Any, max_planes: int = 32) -> Any:
    """The clip's object as convex parts on the clip's poses (preprocessing, not solve time): the decomposition
    ``parts_dir/<object>/`` (``parts_dir/<object>/<body>/`` per rigid body of an articulated object), mirrored when
    the episode is a mirrored left hand.
    """
    from emr.datasets.grab import MIRROR_X
    from emr.tasks.dexterous.object_parts import ConvexPartsObject, load_object_parts

    ep, parts_dir = clip.episode, Path(parts_dir)
    body_parts = (
        [(load_object_parts(parts_dir, f"{ep.meta['object']}/{b.name}"), b.poses) for b in ep.object_bodies]
        if ep.object_bodies
        else [(load_object_parts(parts_dir, ep.meta["object"]), ep.object_poses)]
    )
    if ep.meta.get("mirrored"):
        body_parts = [([p @ MIRROR_X for p in ps], P) for ps, P in body_parts]
    out = ConvexPartsObject.from_bodies(body_parts, max_planes=max_planes)
    out.body_parts_local = [ps for ps, _ in body_parts]
    return out


def mirror_clip_object(obj_right: Any, clip_left: BenchClip) -> Any:
    """Derive ``clip_left``'s mirrored :class:`ConvexPartsObject` from ``obj_right`` in O(P*H)."""
    from emr.tasks.dexterous.object_parts import mirror_convex_parts_object

    ep, bp = clip_left.episode, getattr(obj_right, "body_parts_local", None)
    if not ep.object_bodies:
        poses = np.asarray(ep.object_poses, np.float64)
    elif len(ep.object_bodies) == 1:
        poses = np.asarray(ep.object_bodies[0].poses, np.float64)
    elif bp is not None and len(bp) == len(ep.object_bodies):
        poses = np.concatenate(
            [
                np.repeat(np.asarray(b.poses, np.float64)[:, None], len(ps), 1)
                for ps, b in zip(bp, ep.object_bodies, strict=True)
            ],
            axis=1,
        )
    else:
        raise ValueError("obj_right lacks body_parts_local matching clip_left.episode.object_bodies")
    return mirror_convex_parts_object(obj_right, poses)


def object_grid(mesh: Any, cache_dir: Any) -> Any:
    """The object's distance grid for the anchor depth band and the surface polish: the dense 2 mm grid."""
    from emr.human.penetration_fix import ObjectSDFGrid

    return _lru_ref(
        _MEMOS.setdefault("obj_grid", OrderedDict()),
        (id(mesh), None if cache_dir is None else str(cache_dir)),
        (mesh,),
        lambda: ObjectSDFGrid.cached(mesh, cache_dir),
    )


def united(grid: Any, solid: Any, depth: float, object_only: bool) -> Any:
    """``grid`` united with the region of ``solid`` deeper than ``depth`` (the polish's grid of an open object).
    ``object_only``: ``solid`` is the object's own filled solid (no pocket of the clip's hand), so with
    ``EMR_FAST_PREP`` on the result is kept per grid and solid (the same grid, bit for bit).
    """
    from emr.geometry.cavity import FilledSolid
    from emr.tasks.dexterous.object_parts import plug_signed_distance

    if object_only:
        return _memo("union").get_by_identity(
            [grid, solid, depth], lambda: grid.union(lambda pts: plug_signed_distance(solid, depth, pts))
        )
    if not isinstance(filled := getattr(solid, "filled", None), np.ndarray):
        return grid.union(lambda pts: plug_signed_distance(solid, depth, pts))
    key = (
        id(grid),
        float(depth),
        float(solid.pitch),
        filled.shape,
        np.asarray(solid.origin, np.float64).tobytes(),
        hashlib.sha1(np.packbits(filled.reshape(-1))).digest(),
    )
    s_eval = (
        FilledSolid(
            solid.origin,
            2.0 * float(solid.pitch),
            filled[::2, ::2, ::2],
            int(solid.solid_voxels),
            int(solid.cavity_voxels),
            str(solid.kind),
        )
        if (
            getattr(solid, "_depth", None) is None
            and float(getattr(grid, "spacing", 0.0)) >= 1.9 * float(solid.pitch)
            and min(filled.shape) >= 4
        )
        else solid
    )
    return _lru_ref(
        _MEMOS.setdefault("union_val", OrderedDict()),
        key,
        (grid,),
        lambda: grid.union(lambda pts: plug_signed_distance(s_eval, depth, pts)),
    )


def other_hand_capsules(robot: Any, q_other: np.ndarray, q_own: np.ndarray, margin_mm: float, weight: float) -> dict:
    """The other hand of a two-hand clip for :meth:`DexterousPipeline.run_pair`, in this hand's scene: its collision
    capsules per frame (the other robot hand at ``q_other`` reflected by ``MIRROR_X``: each hand is solved in its own
    scene, the left one mirrored) and the rows' weight.
    """
    from emr.tasks.dexterous.bimanual import _hand_capsules, _segment_distance

    (a, b), (oa, ob), r = _hand_capsules(robot, q_other, True), _hand_capsules(robot, q_own, False), robot._cap_rad_np
    over = np.maximum(
        -(_segment_distance(oa[:, :, None], ob[:, :, None], a[:, None], b[:, None]) - r[:, None] - r[None, :]), 0.0
    ).max(1)
    return {
        "p0": a,
        "p1": b,
        "r": np.maximum(r[None] + 0.5e-3 * float(margin_mm) - 0.5 * over, 0.0),
        "w": float(weight),
        "margin_mm": 0.0,
    }


def cavity_plug(clip: BenchClip, obj: Any, plug_mm: float) -> tuple[Any, tuple[Any, float, dict]] | None:
    """The clip's open object with its inside made solid (``FraxSettings.cavity_plug_mm``): ``(ConvexPartsObject with
    the plug parts or None, (solid, depth in m, report))``; None when the object has no cavity-filled solid or is
    articulated. The solid is the filled solid without the pocket the human hand occupies in the cavity.
    """
    from emr.geometry.cavity import hand_free_solid
    from emr.tasks.dexterous.object_parts import ConvexPartsObject, cavity_plug_parts

    ep = clip.episode
    if clip.penetration_solid is None or ep.object_bodies:
        return None
    from emr.prep import fast_prep

    refs = (clip.penetration_solid, ep.object_mesh, clip.hand.vertices, ep.object_poses)
    solid, pocket = _lru_ref(
        _MEMOS.setdefault("free_solid", OrderedDict()),
        tuple(id(r) for r in refs),
        refs,
        lambda: hand_free_solid(*refs[:3], object_poses=refs[3]),
        limit=4 if fast_prep() else 1,
    )
    depth = 1e-3 * plug_mm
    plug, report = (
        _memo("plug").get_by_identity(
            [solid, depth, obj.max_planes], lambda: cavity_plug_parts(solid, depth, max_planes=obj.max_planes)
        )
        if solid is clip.penetration_solid
        else cavity_plug_parts(solid, depth, max_planes=obj.max_planes)
    )
    return (ConvexPartsObject(list(obj.parts) + plug, ep.object_poses, max_planes=obj.max_planes) if plug else None), (
        solid,
        depth,
        {**report, **pocket},
    )


class DexterousPipeline:
    """The dexterous methods of one robot hand, run clip by clip."""

    def __init__(
        self,
        robot: Any,
        task: Any = None,
        *,
        objective: Any = None,
        sdf_cache_dir: Any = None,
        score: bool = True,
        keypoint_settings: Any = None,
    ) -> None:
        if task is None:
            from emr import params
            from emr.paths import resolve_repo_path
            from emr.tasks.dexterous.config import load_task_config

            task = load_task_config(
                resolve_repo_path(
                    params.task_config_path(
                        "dexterous", "mano", str(getattr(getattr(robot, "config", None), "name", "sharpa_wave"))
                    )
                )
            )
        self.robot, self.task, self.objective = robot, task, (task.objective if objective is None else objective)
        self.sdf_cache_dir, self.score, self.keypoint_settings = sdf_cache_dir, bool(score), keypoint_settings
        self._frax, self._keypoints, self._keypoints_variants = {}, None, {}
        self._body_surface: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.score_seconds = 0.0

    def settings(self, variant: str) -> Any:
        """The frax settings of ``variant`` from the task config."""
        return self.task.settings(variant)

    def frax(self, variant: str) -> Any:
        """The :class:`FraxRetargeter` of a variant (built once)."""
        if variant not in self._frax:
            from emr.tasks.dexterous.solver import FraxRetargeter

            self._frax[variant] = FraxRetargeter(
                self.robot, self.objective, variant=variant, settings=self.task.settings(variant)
            )
        return self._frax[variant]

    @property
    def keypoints(self) -> Any:
        """The :class:`InteractionMeshRetargeter` (built once)."""
        if self._keypoints is None:
            from emr.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

            self._keypoints = InteractionMeshRetargeter(self.robot, self.keypoint_settings)
        return self._keypoints

    def _keypoints_for(self, variant: str | None) -> Any:
        if self.keypoint_settings is not None or variant is None or variant == KEYPOINTS:
            return self.keypoints
        st = self.settings(variant)
        kp_geom = st.keypoint_collision_geometry or st.collision_geometry
        if kp_geom == "surface" and st.keypoint_parts_per_link <= 0 and st.keypoint_row_penalty <= 0:
            return self.keypoints
        from emr.tasks.dexterous.config import InteractionMeshSettings
        from emr.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

        kw = {
            **({"collision_geometry": kp_geom} if kp_geom != "surface" else {}),
            **({"parts_per_link": int(st.keypoint_parts_per_link)} if st.keypoint_parts_per_link > 0 else {}),
            **({"row_penalty": float(st.keypoint_row_penalty)} if st.keypoint_row_penalty > 0 else {}),
        }
        kp_st = dataclasses.replace(InteractionMeshSettings(), **kw)
        if kp_st not in self._keypoints_variants:
            self._keypoints_variants[kp_st] = InteractionMeshRetargeter(self.robot, kp_st)
        return self._keypoints_variants[kp_st]

    def needs_keypoints(self, names: Sequence[str]) -> bool:
        """Whether running ``names`` solves the keypoints + object mesh method (itself or as a prior)."""
        return any(n in KEYPOINT_METHODS or self.settings(n).init_source == "keypoints" for n in names)

    def _keypoint_solvers(self) -> list[Any]:
        return [*([self._keypoints] if self._keypoints is not None else []), *self._keypoints_variants.values()]

    def release(self) -> None:
        """Drop every compiled program (they are rebuilt on the next clip): frees their memory."""
        for obj in (*self._frax.values(), *self._keypoint_solvers()):
            obj.release()

    def _sdf_cache(self) -> Any:
        from emr.eval.grab_bench import default_cache_dir

        return self.sdf_cache_dir if self.sdf_cache_dir is not None else (default_cache_dir() / "sdf")

    def _timed(self, fn: Any) -> Any:
        ts = time.perf_counter()
        out = fn()
        self.score_seconds += time.perf_counter() - ts
        return out

    def _metrics(self, q: np.ndarray, clip: BenchClip) -> Any:
        return self._timed(lambda: evaluate_clip(self.robot, q, clip)) if self.score else None

    def _raw_contact_rate(self, q_raw: np.ndarray, clip: BenchClip) -> float:
        return self._timed(lambda: evaluate_trajectory(self.robot, q_raw, clip.anchors, name=clip.name).summary())[
            "contact_rate"
        ]

    def run_keypoints(
        self,
        clip: BenchClip,
        obj: Any,
        *,
        score: bool = True,
        solver: Any = None,
        settings: Any = None,
        method_name: str = KEYPOINTS,
    ) -> MethodRun:
        """The keypoints + object mesh method on one clip: the 21 keypoints, the object mesh (its bodies for an
        articulated object), its convex parts and poses only (no anchors, no hand mesh), graded like the frax
        methods. ``score=False``: no metrics (``metrics`` None), for a solve used only as another method's prior.
        """
        ep, t0 = clip.episode, time.perf_counter()
        kw: dict[str, Any] = {"hand": clip.hand, **({} if settings is None else {"settings": settings})}
        if getattr(clip, "anchors", None) is not None:
            kw["contact_mask"] = np.asarray(clip.anchors.active, dtype=bool).any(axis=1)
        res = (self.keypoints if solver is None else solver).retarget(
            clip.hand.keypoints,
            list(ep.object_bodies) if ep.object_bodies else ep.object_mesh,
            ep.object_poses,
            obj,
            fps=clip.hand.fps,
            **kw,
        )
        info = {
            "timing": dict(res.timing),
            "object_info": {"kind": "mesh", "parts": obj.info()},
            "diagnostics": dict(res.diagnostics),
            "q_raw": res.q_raw,
            "q_init": res.q if res.q_filtered is None else res.q_filtered,
        }
        return MethodRun(
            method_name,
            res.q,
            self._metrics(res.q, clip) if score else None,
            time.perf_counter() - t0,
            float(res.timing["fps"]),
            info,
        )

    def run_frax(
        self,
        clip: BenchClip,
        variant: str,
        obj: Any = None,
        *,
        solver_anchors: Any = None,
        solver_hand: Any = None,
        prior: MethodRun | None = None,
        cavity: tuple[Any, float, dict] | None = None,
        other_hand: dict | None = None,
        keep_state: bool = False,
        resume: dict | None = None,
        window: np.ndarray | None = None,
        window_opts: dict | None = None,
        raw_obj: Any = None,
        _defer_post: bool = False,
    ) -> MethodRun:
        """One frax variant on one clip, graded with the App. G metrics (against the clip's anchors). ``obj``: the
        object the solver collides with (None: the anchors' pseudo-object); ``solver_hand`` / ``solver_anchors``
        replace what the solver sees.
        """
        fx, t0 = self.frax(variant), time.perf_counter()
        st = fx.settings
        if st.init_source == "keypoints" and prior is None:
            raise ValueError(f"frax variant {variant!r} starts from the keypoints + object mesh solve: pass prior")
        anchors, base_obj, anc_geom = (
            (clip.anchors if solver_anchors is None else solver_anchors),
            (obj if raw_obj is None else raw_obj),
            (st.anchor_geometry or st.surface_geometry),
        )
        if st.surface_geometry not in ("mesh", "parts") or anc_geom not in ("mesh", "parts"):
            raise ValueError(
                f"surface_geometry / anchor_geometry must be 'mesh' or 'parts', got {st.surface_geometry!r} / "
                f"{anc_geom!r}"
            )
        has_parts, clamp, grid, anc_grid = base_obj is not None and hasattr(base_obj, "parts"), None, None, None
        if (st.anchor_max_depth_mm >= 0 or st.surface_iters > 0) and not clip.episode.object_bodies:
            from emr.tasks.dexterous.parts_collision import parts_sdf_grid

            def mk_g(gk):
                if gk == "parts" and has_parts:
                    g = parts_sdf_grid(base_obj.parts, self._sdf_cache())
                else:
                    g = object_grid(clip.episode.object_mesh, self._sdf_cache())
                if g is None or cavity is None:
                    return g
                return united(g, cavity[0], cavity[1], cavity[0] is clip.penetration_solid)

            grid = mk_g(st.surface_geometry) if st.surface_iters > 0 else None
            anc_grid = (
                (grid if (grid is not None and anc_geom == st.surface_geometry) else mk_g(anc_geom))
                if st.anchor_max_depth_mm >= 0
                else None
            )
        min_d = 1e-3 * st.anchor_min_depth_mm if st.anchor_min_depth_mm >= 0 else None
        if st.anchor_max_depth_mm >= 0 and anc_grid is not None:
            from emr.contact.anchor_depth import clamp_anchor_depth

            anchors, clamp = clamp_anchor_depth(
                anchors,
                clip.episode.object_mesh,
                clip.episode.object_poses,
                1e-3 * st.anchor_max_depth_mm,
                grid=anc_grid,
                min_depth_m=min_d,
                pull_m=1e-3 * st.anchor_pull_mm,
            )
        if st.anchor_max_depth_mm >= 0 and clip.episode.object_bodies and getattr(st, "anchor_band_bodies", False):
            from emr.contact.anchor_depth import clamp_anchor_depth_bodies

            anchors, clamp = clamp_anchor_depth_bodies(
                anchors,
                *self.body_surface(
                    clip,
                    st if anc_geom == st.surface_geometry else dataclasses.replace(st, surface_geometry=anc_geom),
                    obj=base_obj,
                )[0],
                1e-3 * st.anchor_max_depth_mm,
                min_depth_m=min_d,
                pull_m=1e-3 * st.anchor_pull_mm,
            )
        q_init = prior.info.get("q_init", prior.q) if (st.init_source == "keypoints" and prior is not None) else None
        surface, body_report = (
            self.body_surface(clip, st, obj=base_obj)
            if (st.surface_iters > 0 and clip.episode.object_bodies)
            else (((grid, clip.episode.object_poses) if st.surface_iters > 0 and grid is not None else None), None)
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*thumb map's training range.*")
            res = fx.retarget(
                clip.hand if solver_hand is None else solver_hand,
                anchors,
                obj,
                q_init=q_init,
                surface=surface,
                prepared=True,
                other_hand=other_hand,
                keep_state=keep_state,
                resume=resume,
                window=window,
                window_opts=window_opts,
                project_object=base_obj,
                log_costs=False,
                skip_project=_defer_post,
            )
        if q_init is not None:
            ps = float(prior.info["timing"]["solve_s"])
            res.timing["prior_solve_s"], res.timing["solve_s"] = ps, res.timing["solve_s"] + ps
            res.timing["fps"] = len(res.q) / res.timing["solve_s"]
        wall, diag = (
            time.perf_counter() - t0,
            {
                **res.diagnostics,
                **(
                    {}
                    if (not self.score or _defer_post)
                    else {"contact_rate_raw": self._raw_contact_rate(res.q_raw, clip)}
                ),
                **{
                    k: v
                    for k, v in (
                        ("anchor_depth_clamp", clamp),
                        ("cavity_plug", None if cavity is None else cavity[2]),
                        ("surface_bodies", body_report),
                    )
                    if v is not None
                },
            },
        )
        info: dict[str, Any] = {
            "timing": dict(res.timing),
            "object_info": {k: v for k, v in res.object_info.items() if k != "human_penetration_mm"},
            "human_penetration_mm_max": float(np.max(res.object_info.get("human_penetration_mm", [0.0]))),
            "feasible_frames": float(res.diagnostics.get("feasible_frames", 1.0)),
            "all_rejected_iterations": 0.0,
            "diagnostics": diag,
            "q_raw": res.q_raw,
            "q_init": res.q_init,
            **({"_state": res.state} if keep_state else {}),
            **(
                {"_deferred": (variant, getattr(fx, "_last_fr", None), obj if base_obj is None else base_obj)}
                if _defer_post
                else {}
            ),
        }
        return MethodRun(
            fx.variant, res.q, None if _defer_post else self._metrics(res.q, clip), wall, float(res.timing["fps"]), info
        )

    def _finish_deferred(self, run: MethodRun, clip: BenchClip) -> tuple[MethodRun, float]:
        if (deferred := run.info.pop("_deferred", None)) is None:
            return run, 0.0
        variant, fr_def, proj_obj = deferred
        fx, q_fin, extra_s = self.frax(variant), run.q, 0.0
        if (
            fr_def is not None
            and fx.settings.parts_project_iters > 0
            and proj_obj is not None
            and hasattr(proj_obj, "num_parts")
        ):
            q_fin, p_info, p_comp, extra_s = fx.project_trajectory(q_fin, fr_def, proj_obj)
            t = run.info["timing"]
            t["compile_s"], t["project_s"], t["solve_s"], run.info["diagnostics"]["parts_project"] = (
                t.get("compile_s", 0.0) + p_comp,
                extra_s,
                t["solve_s"] + extra_s,
                p_info,
            )
        if self.score:
            run.info["diagnostics"]["contact_rate_raw"] = self._raw_contact_rate(run.info["q_raw"], clip)
        return dataclasses.replace(run, q=q_fin, metrics=self._metrics(q_fin, clip)), extra_s

    def body_surface(self, clip: BenchClip, st: Any, obj: Any = None) -> tuple[tuple[list, list], list[dict]]:
        """The surface polish's object for an articulated clip (preprocessing, not solve time): ``([distance grid of
        each rigid body, body frame], [poses [T, 4, 4] of each body])`` and a report per body.
        """
        from emr.geometry.cavity import hand_free_solid
        from emr.prep import fast_prep, reserve
        from emr.tasks.dexterous.parts_collision import parts_sdf_grid

        plug, body_parts = (
            (float(st.cavity_plug_mm) if st.cavity_plug_mm >= 0 else None),
            getattr(obj, "body_parts_local", None),
        )
        use_parts = getattr(st, "surface_geometry", "mesh") == "parts" and body_parts is not None
        geom_key, bs_key = ("parts" if use_parts else "mesh"), (id(clip), plug, "parts" if use_parts else "mesh")

        def _build_bs() -> tuple[tuple[list, list], list[dict]]:
            bodies = list(clip.episode.object_bodies)
            if fast_prep():
                reserve(2 * len(bodies) + 2)
            solids = (
                clip.penetration_solid if isinstance(clip.penetration_solid, (list, tuple)) else [None] * len(bodies)
            )
            cache, grids, report = self._sdf_cache(), [], []
            for idx_b, (body, solid) in enumerate(zip(bodies, solids, strict=True)):
                grid = (
                    parts_sdf_grid(body_parts[idx_b], cache)
                    if (use_parts and idx_b < len(body_parts))
                    else object_grid(body.mesh, cache)
                )
                rep: dict[str, Any] = {"body": body.name, "cavity": False, "geometry": geom_key}
                if solid is not None and st.cavity_plug_mm >= 0:
                    free, pocket = hand_free_solid(solid, body.mesh, clip.hand.vertices, object_poses=body.poses)
                    grid, rep = (
                        united(grid, free, 1e-3 * st.cavity_plug_mm, free is solid),
                        {**rep, "cavity": True, **pocket},
                    )
                grids.append(grid), report.append(rep)
            return (grids, [np.asarray(b.poses, np.float64) for b in bodies]), report

        return _lru_ref(self._body_surface, bs_key, (clip,), _build_bs)

    def run_clip(
        self,
        clip: BenchClip,
        names: Sequence[str],
        obj: Any = None,
        *,
        solver_anchors: Any = None,
        solver_hand: Any = None,
        other_hand: dict | None = None,
        prior: MethodRun | None = None,
        other_hand_names: Sequence[str] | None = None,
        keep_state: bool = False,
        resume: dict | None = None,
        window: np.ndarray | None = None,
        window_opts: dict | None = None,
        _defer_for: set[str] | None = None,
    ) -> dict[str, MethodRun]:
        """Run ``names`` (frax variants and / or :data:`KEYPOINTS`) on one clip, each with everything its settings ask
        for; returns the runs by name.
        """
        from emr.tasks.dexterous.config import InteractionMeshSettings

        names, plugs = [n if n in KEYPOINT_METHODS else (self.settings(n) and n) for n in names], {}
        if obj is None and self.needs_keypoints(names):
            raise ValueError(
                f"{[n for n in names if n in KEYPOINT_METHODS or self.settings(n).init_source == 'keypoints']} need "
                "convex parts (clip_object)"
            )

        def plugged(name):
            if obj is None:
                return None
            if name == KEYPOINTS:
                mm = float(self.keypoints.settings.cavity_plug_mm)
            elif name == KEYPOINTS_FAST:
                mm = float(InteractionMeshSettings.fast().cavity_plug_mm)
            else:
                mm = float(self.settings(name).cavity_plug_mm)
            if mm < 0:
                return None
            if mm not in plugs:
                plugs[mm] = cavity_plug(clip, obj, mm)
            return plugs[mm]

        def seen(pl):
            return obj if pl is None or pl[0] is None else pl[0]

        kp_plug = plugged(KEYPOINTS) if KEYPOINTS in names else None
        kp_obj, prior_obj, prior_solver = (seen(kp_plug) if KEYPOINTS in names else None), None, None
        if any(
            n == KEYPOINTS or (n not in KEYPOINT_METHODS and self.settings(n).init_source == "keypoints") for n in names
        ):
            first = next(
                (n for n in names if n not in KEYPOINT_METHODS and self.settings(n).init_source == "keypoints"), None
            )
            prior_obj, prior_solver = (kp_obj if first is None else seen(plugged(first))), self._keypoints_for(first)
            prior = (
                self.run_keypoints(
                    clip,
                    prior_obj,
                    score=(KEYPOINTS in names and prior_obj is kp_obj and prior_solver is self.keypoints),
                    **({} if prior_solver is self.keypoints else {"solver": prior_solver}),
                )
                if prior is None
                else prior
            )
        self.last_prior, runs = prior, {}
        from emr.prep import fast_prep

        if (
            prior_solver is not None
            and _defer_for is None
            and not fast_prep()
            and not any(n in KEYPOINT_METHODS for n in names)
        ):
            prior_solver.release()
        for n in names:
            if n in KEYPOINT_METHODS:
                pl = kp_plug if n == KEYPOINTS else plugged(KEYPOINTS_FAST)
                runs[n] = (
                    (
                        prior
                        if (prior_obj is kp_obj and prior_solver is self.keypoints)
                        else self.run_keypoints(clip, kp_obj)
                    )
                    if n == KEYPOINTS
                    else self.run_keypoints(
                        clip,
                        seen(pl),
                        score=self.score,
                        settings=InteractionMeshSettings.fast(),
                        method_name=KEYPOINTS_FAST,
                    )
                )
                runs[n].info["diagnostics"].update({} if pl is None else {"cavity_plug": pl[1][2]})
            else:
                pl, rs = plugged(n), (None if resume is None else resume.get(n))
                runs[n] = self.run_frax(
                    clip,
                    n,
                    seen(pl),
                    other_hand=other_hand if (other_hand_names is None or n in other_hand_names) else None,
                    solver_anchors=solver_anchors,
                    solver_hand=solver_hand,
                    prior=prior,
                    cavity=None if pl is None else pl[1],
                    keep_state=keep_state,
                    resume=rs,
                    window=None if rs is None else window,
                    window_opts=window_opts,
                    raw_obj=obj,
                    _defer_post=bool(_defer_for and n in _defer_for),
                )
        return runs

    def run_pair(
        self,
        clip_r: BenchClip,
        clip_l: BenchClip,
        names: Sequence[str],
        obj_r: Any,
        obj_l: Any,
        *,
        rounds: int = 2,
        margin_mm: float = 2.0,
        weight: float = 100.0,
        pair: Sequence[str] | None = None,
        window: bool = True,
        window_pad: int = 2,
        window_slack_mm: float = 1.0,
        window_opts: dict | None = None,
        shared_program: bool = True,
        separate_mm: float | None = 0.5,
    ) -> tuple[dict[str, MethodRun], dict[str, MethodRun], dict]:
        """Both hands of a two-hand clip (``clip_l``: the left hand loaded mirrored) with the alternating symmetric
        solve: round 0 solves each hand alone (:meth:`run_clip`); each of ``rounds`` further rounds solves every hand
        again against the other hand's result of the previous round: rows between its collision capsules and the
        other hand's, each hand taking half of the margin and half of the previous overlap
        (:func:`other_hand_capsules`; the two solves of a round are independent and either order gives the same
        result).
        """
        from emr.tasks.dexterous.bimanual import hand_gap_mm, separate_hands

        names = list(names)
        frax = [n for n in names if n not in KEYPOINT_METHODS and (pair is None or n in pair)]
        windowed, C = (
            {n for n in frax if window and not self.settings(n).polish},
            int(self.robot.capsule_radius.shape[0]),
        )
        oh0 = (
            {
                k: {
                    "p0": np.full((c.num_frames, C, 3), 1e3),
                    "p1": np.full((c.num_frames, C, 3), 1e3),
                    "r": np.zeros((c.num_frames, C)),
                    "w": float(weight),
                    "margin_mm": 0.0,
                }
                for c, k in ((clip_r, "r"), (clip_l, "l"))
            }
            if (shared_program and frax and int(rounds) > 0)
            else {}
        )
        keep, defer0 = bool(windowed) and int(rounds) > 0, (set(frax) if int(rounds) > 0 else None)
        runs_r, prior_r = (
            self.run_clip(
                clip_r, names, obj_r, other_hand=oh0.get("r"), other_hand_names=frax, keep_state=keep, _defer_for=defer0
            ),
            self.last_prior,
        )
        runs_l, prior_l = (
            self.run_clip(
                clip_l, names, obj_l, other_hand=oh0.get("l"), other_hand_names=frax, keep_state=keep, _defer_for=defer0
            ),
            self.last_prior,
        )
        from emr.prep import fast_prep

        if not fast_prep() and not any(n in KEYPOINT_METHODS for n in names):
            for kp in self._keypoint_solvers():
                kp.release()
        solve = {n: [runs_r[n].info["timing"]["solve_s"], runs_l[n].info["timing"]["solve_s"]] for n in frax}
        report: dict[str, Any] = {
            "rounds": int(rounds),
            "margin_mm": float(margin_mm),
            "weight": float(weight),
            "rounds_done": {},
            **(
                {"window": True, "window_pad": int(window_pad), "window_slack_mm": float(window_slack_mm)}
                if windowed
                else {}
            ),
            **({"shared_program": True} if shared_program else {}),
        }
        wrep: dict[str, list] = {}

        for n in frax:
            done, wrep[n], win_n, kp_init = 0, [], n in windowed, self.settings(n).init_source == "keypoints"
            for r_idx in range(int(rounds)):
                if float((gap := hand_gap_mm(self.robot, runs_r[n].q, runs_l[n].q)).min()) >= margin_mm:
                    break
                done += 1
                oh_r, oh_l = (
                    other_hand_capsules(self.robot, runs_l[n].q, runs_r[n].q, margin_mm, weight),
                    other_hand_capsules(self.robot, runs_r[n].q, runs_l[n].q, margin_mm, weight),
                )
                kw: dict[str, Any] = {"_defer_for": None if (r_idx + 1 == int(rounds)) else {n}}
                if win_n:
                    core = gap < margin_mm + window_slack_mm
                    win = core.copy()
                    for k in range(1, int(window_pad) + 1):
                        win[:-k] |= core[k:]
                    kw.update(keep_state=True, window=win, window_opts=window_opts)
                new_r = self.run_clip(
                    clip_r,
                    [n],
                    obj_r,
                    other_hand=oh_r,
                    prior=prior_r,
                    resume={n: runs_r[n].info["_state"]} if win_n else None,
                    **kw,
                )[n]
                new_l = self.run_clip(
                    clip_l,
                    [n],
                    obj_l,
                    other_hand=oh_l,
                    prior=prior_l,
                    resume={n: runs_l[n].info["_state"]} if win_n else None,
                    **kw,
                )[n]
                if win_n:
                    wrep[n].append(
                        {
                            "window_frames": int(win.sum()),
                            "ranges": np.flatnonzero(np.diff(np.r_[0, win.astype(np.int8), 0])).reshape(-1, 2).tolist(),
                            "right": new_r.info["timing"].get("window"),
                            "left": new_l.info["timing"].get("window"),
                        }
                    )
                solve[n][0] += new_r.info["timing"]["solve_s"] - (
                    prior_r.info["timing"]["solve_s"] if kp_init and prior_r else 0.0
                )
                solve[n][1] += new_l.info["timing"]["solve_s"] - (
                    prior_l.info["timing"]["solve_s"] if kp_init and prior_l else 0.0
                )
                runs_r, runs_l = {**runs_r, n: new_r}, {**runs_l, n: new_l}
            (fin_r, ex_r), (fin_l, ex_l) = (
                self._finish_deferred(runs_r[n], clip_r),
                self._finish_deferred(runs_l[n], clip_l),
            )
            solve[n][0], solve[n][1], runs_r, runs_l, report["rounds_done"][n] = (
                solve[n][0] + ex_r,
                solve[n][1] + ex_l,
                {**runs_r, n: fin_r},
                {**runs_l, n: fin_l},
                done,
            )

        for n in frax:
            for runs, k in ((runs_r, 0), (runs_l, 1)):
                t = runs[n].info["timing"]
                t["solve_s_last_round"], t["solve_s"] = t["solve_s"], solve[n][k]
                t["fps"] = runs[n].fps = len(runs[n].q) / t["solve_s"]
                rep = {
                    **report,
                    "rounds_done": report["rounds_done"][n],
                    **({"window_rounds": wrep[n]} if n in windowed else {}),
                }
                runs[n].info["diagnostics"]["pair_solve"] = (
                    {k_r: v_r for k_r, v_r in rep.items() if k_r not in ("window", "window_pad", "window_slack_mm")}
                    if (windowed and n not in windowed)
                    else rep
                )
        if separate_mm is not None:
            report["separate_mm"] = float(separate_mm)
            for n in (m for m in names if float(hand_gap_mm(self.robot, runs_r[m].q, runs_l[m].q).min()) < 0.0):
                ts = time.perf_counter()
                (q_r, q_l, srep), sep_s = (
                    separate_hands(self.robot, runs_r[n].q, runs_l[n].q, separate_mm),
                    time.perf_counter() - ts,
                )
                for runs, q_new, clip in ((runs_r, q_r, clip_r), (runs_l, q_l, clip_l)):
                    r, t = runs[n], runs[n].info["timing"]
                    r.info.setdefault("diagnostics", {})["hand_separation"], t["separate_s"], t["solve_s"] = (
                        srep,
                        sep_s,
                        t["solve_s"] + sep_s,
                    )
                    t["fps"] = len(q_new) / t["solve_s"]
                    runs[n] = dataclasses.replace(r, q=q_new, metrics=self._metrics(q_new, clip), fps=t["fps"])
        for r in (*runs_r.values(), *runs_l.values()):
            r.info.pop("_state", None)
        return runs_r, runs_l, report

    def retarget_clip(
        self, clip: BenchClip, name: str, obj: Any = None, *, solver_anchors: Any = None, solver_hand: Any = None
    ) -> MethodRun:
        """One method on one clip (:meth:`run_clip` with a single name): ``MethodRun`` with ``q`` (``[T, 6 + n]``: root
        translation, axis-angle, joints), ``metrics``, ``fps`` (frames / solve s) and ``info`` (``timing``,
        ``diagnostics``, ``q_raw``, ``q_init``, ...).
        """
        return self.run_clip(clip, [name], obj, solver_anchors=solver_anchors, solver_hand=solver_hand)[name]


def retarget_clip(
    robot: Any,
    clip: BenchClip,
    name: str = "surface",
    obj: Any = None,
    *,
    task: Any = None,
    objective: Any = None,
    **kw: Any,
) -> MethodRun:
    """One method on one clip with a pipeline built for this call (:class:`DexterousPipeline`; keep one pipeline instead
    when solving several clips: it keeps the compiled programs).
    """
    return DexterousPipeline(robot, task, objective=objective, **kw).retarget_clip(clip, name, obj)


__all__ = [
    "KEYPOINTS",
    "KEYPOINTS_FAST",
    "DexterousPipeline",
    "cavity_plug",
    "clip_object",
    "mirror_clip_object",
    "retarget_clip",
]
