"""Result of a dexterous retargeting run and its per-clip feasibility diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig


@dataclass
class RetargetResult:
    """Output of :meth:`extreme_motion_retargeting.tasks.dexterous.FraxRetargeter.retarget` (numpy, float64; pad axis =
    ``robot.pad_links``).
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
    state: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def num_frames(self) -> int:
        """Number of frames."""
        return len(self.q)

    @property
    def fps(self) -> float:
        """Solve frames per second (``timing["fps"]``; NaN when missing)."""
        return float(self.timing.get("fps", float("nan")))


def solver_diagnostics(
    log: list[dict[str, Any]],
    object_info: dict[str, Any],
    active_pads: np.ndarray,
    config: SolverConfig,
    has_object: bool = True,
) -> dict[str, Any]:
    """Per-clip feasibility instrumentation of a run (no effect on q)."""
    T = len(log)
    out: dict[str, Any] = {
        "frames": int(len(active_pads)) if not T else T,
        "num_iterations": 1,
        "has_object": bool(has_object),
    }
    if (h := object_info.get("human_penetration_mm")) is not None and len(h):
        h = np.asarray(h, np.float64)
        anch = h[np.asarray(active_pads, bool).any(axis=1)]
        out.update(
            human_depth_mm_median=float(np.median(h)),
            human_depth_mm_p90=float(np.percentile(h, 90)),
            human_depth_mm_max=float(h.max()),
            human_depth_mm_median_anchor_frames=float(np.median(anch)) if anch.size else None,
            human_depth_frac_gt_delta_max=float(np.mean(h > config.delta_max_mm)),
        )
    else:
        out.update(
            human_depth_mm_median=None,
            human_depth_mm_p90=None,
            human_depth_mm_max=None,
            human_depth_mm_median_anchor_frames=None,
            human_depth_frac_gt_delta_max=None,
        )
    if T:
        allow = np.asarray([r.get("hard_allow_mm", config.delta_max_mm) for r in log], np.float64)
        init_pen, n_rej = (
            np.asarray([r.get("init_max_penetration_mm", 0.0) for r in log], np.float64),
            np.asarray([r["all_rejected_iterations"] for r in log], np.float64),
        )
        out.update(
            q_init_reject_frac=float(np.mean([bool(r.get("init_rejected", False)) for r in log])),
            q_init_pen_reject_frac=float(np.mean(init_pen > allow)) if has_object else 0.0,
            q_init_depth_mm_median=float(np.median(init_pen)),
            all_rejected_frac=float(n_rej.sum() / T),
            all_rejected_iterations_per_frame=float(n_rej.mean()),
            feasible_frames=float(np.mean([bool(r["feasible"]) for r in log])),
            solution_depth_mm_median=float(np.median([r["max_penetration_mm"] for r in log])),
            hard_allow_mm_median=float(np.median(allow)),
        )
    return out


__all__ = ["RetargetResult", "solver_diagnostics"]
