"""Result of a dexterous retargeting run and its per-clip feasibility diagnostics.

:class:`RetargetResult` is what :class:`extreme_motion_retargeting.tasks.dexterous.FraxRetargeter`
returns; :func:`solver_diagnostics` summarises a run's per-frame log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig


@dataclass
class RetargetResult:
    """Output of :meth:`extreme_motion_retargeting.tasks.dexterous.FraxRetargeter.retarget` (numpy, float64; pad axis = ``robot.pad_links``).

    q: ``[T, dof]`` filtered trajectory (the method's output). q_raw: ``[T, dof]`` per-frame
    solutions before filtering (wrist rotation in the principal chart, ``|omega| <= pi``). q_init: ``[T, dof]`` geometric initialization.
    s_star_local: ``[T, F, 3]`` selected contact point of each active pad in its link frame
    (at ``q_raw``; NaN for inactive pads). s_star_world: same in the world frame.
    active_pads: ``[T, F]`` bool. pad_c, pad_d ``[T, F, 3]``, pad_force ``[T, F]``: the merged
    anchors the costs used. cost_log: one dict per frame (cost groups of the returned
    candidate, hard-test values, solver statistics). timing: seconds and FPS. object_info:
    the object field used (kind, w_obj; for a pseudo-object its point count and, when the hand
    has a mesh, the per-frame depth of the human mesh inside it, ``human_penetration_mm``).
    diagnostics: per-clip feasibility instrumentation (:func:`solver_diagnostics`).
    """

    q: np.ndarray
    q_raw: np.ndarray
    q_init: np.ndarray
    s_star_local: np.ndarray
    s_star_world: np.ndarray
    active_pads: np.ndarray
    pad_c: np.ndarray
    pad_d: np.ndarray
    pad_force: np.ndarray
    cost_log: list[dict[str, Any]]
    timing: dict[str, float]
    pad_links: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    object_info: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # the solve's internal state (``FraxRetargeter.retarget(keep_state=True)``): what a windowed re-solve of
    # the same clip resumes from (``resume=``); not part of the output
    state: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def num_frames(self) -> int:
        return len(self.q)

    @property
    def fps(self) -> float:
        return float(self.timing.get("fps", float("nan")))


def _stat(x: np.ndarray, fn: Any) -> float | None:
    x = np.asarray(x, np.float64)
    return float(fn(x)) if x.size else None


def solver_diagnostics(log: list[dict[str, Any]], object_info: dict[str, Any], active_pads: np.ndarray,
                       config: SolverConfig, has_object: bool = True) -> dict[str, Any]:
    """Per-clip feasibility instrumentation of a run (no effect on q).

    * ``human_depth_mm_median`` / ``_p90`` / ``_max``: per-frame depth of the deepest human
      mesh vertex inside the object field, over all frames (``_median_anchor_frames``: frames
      with an active pad only); ``human_depth_frac_gt_delta_max``: fraction of frames deeper
      than ``delta_max_mm``. None without a hand mesh.
    * ``q_init_reject_frac``: fraction of frames whose ``q^init[t]`` fails the App. D hard
      tests (penetration or palm-finger gap) under the frame's targets;
      ``q_init_pen_reject_frac``: the penetration test alone (``max_s delta_s >`` allowance),
      ``q_init_depth_mm_median``: median of ``max_s delta_s`` at ``q^init``.
    * ``all_rejected_frac`` / ``all_rejected_iterations_per_frame``: the log's
      ``all_rejected_iterations`` over the ``num_iterations`` (1) solves per frame (0 for the
      frax solver, which keeps these keys of the stored record).
    * ``feasible_frames``: fraction of frames whose returned pose passes the hard tests;
      ``solution_depth_mm_median``: median ``max_s delta_s`` of the per-frame solution.
    * ``hard_allow_mm_median``: median penetration allowance of the hard test (``delta_max_mm``).
    """
    T = len(log)
    K = 1  # one solve per frame
    out: dict[str, Any] = {"frames": T, "num_iterations": K, "has_object": bool(has_object)}
    h = object_info.get("human_penetration_mm")
    if h is not None and len(h):
        h = np.asarray(h, np.float64)
        anchored = np.asarray(active_pads, bool).any(axis=1)
        out.update(
            human_depth_mm_median=float(np.median(h)), human_depth_mm_p90=float(np.percentile(h, 90)),
            human_depth_mm_max=float(h.max()),
            human_depth_mm_median_anchor_frames=_stat(h[anchored], np.median),
            human_depth_frac_gt_delta_max=float(np.mean(h > config.delta_max_mm)),
        )
    else:
        out.update(human_depth_mm_median=None, human_depth_mm_p90=None, human_depth_mm_max=None,
                   human_depth_mm_median_anchor_frames=None, human_depth_frac_gt_delta_max=None)
    if T:
        allow = np.asarray([r.get("hard_allow_mm", config.delta_max_mm) for r in log], np.float64)
        init_pen = np.asarray([r.get("init_max_penetration_mm", 0.0) for r in log], np.float64)
        n_rej = np.asarray([r["all_rejected_iterations"] for r in log], np.float64)
        sol_pen = np.asarray([r["max_penetration_mm"] for r in log], np.float64)
        pen_test = bool(has_object)
        out.update(
            q_init_reject_frac=float(np.mean([bool(r.get("init_rejected", False)) for r in log])),
            q_init_pen_reject_frac=float(np.mean(init_pen > allow)) if pen_test else 0.0,
            q_init_depth_mm_median=float(np.median(init_pen)),
            all_rejected_frac=float(n_rej.sum() / (K * T)),
            all_rejected_iterations_per_frame=float(n_rej.mean()),
            feasible_frames=float(np.mean([bool(r["feasible"]) for r in log])),
            solution_depth_mm_median=float(np.median(sol_pen)),
            hard_allow_mm_median=float(np.median(allow)),
        )
    return out


__all__ = ["RetargetResult", "solver_diagnostics"]
