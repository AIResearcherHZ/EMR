"""Settings of the contact-anchored dexterous retargeting."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SolverConfig:
    """The per-frame objective; defaults are the values of CARD's Tab. 5."""

    w_c: float = 40.0
    lam: float = 2.0
    r_mm: float = 10.0
    alpha_proximal: float = 0.0
    alpha_middle: float = 0.15
    alpha_distal: float = 0.15
    alpha_palm: float = 0.0
    w_fix: float = 2.5
    rho_gain: float = 0.5
    w_tip: float = 3.0
    w_n: float = 60.0
    w_b: float = 20.0
    w_theta: float = 0.1
    w_t: float = math.sqrt(5.0**2 + 10.0**2)
    w_omega: float = 10.0
    w_self: float = 1.5
    m_mm: float = 6.0
    m_self_mm: float | None = None
    w_obj_pseudo: float = 3.5
    w_obj_mesh: float = 14.0
    w_obj: float | None = None
    eps_mm: float = 2.0
    delta_max_mm: float = 3.0
    palm_gap_exact_within_m: float = 0.01
    vel_cap_theta_rad: float = 0.25
    vel_cap_t_m: float = 0.020
    warm_start_prev: float = 0.5
    use_filter: bool = True
    sg_window: int = 15
    sg_order: int = 3
    sg_mode: str = "interp"
    init_thumb_map: str | None = None
    pseudo_min_points: int = 4
    pseudo_min_inradius_mm: float = 3.0

    def __post_init__(self) -> None:
        if self.pseudo_min_points < 4 or self.pseudo_min_inradius_mm < 0:
            raise ValueError("pseudo_min_points must be >= 4 and pseudo_min_inradius_mm >= 0")
        if self.palm_gap_exact_within_m * 1000.0 < self.m_mm:
            raise ValueError("palm_gap_exact_within_m must be >= m")
        if self.m_self_mm is not None and not self.m_self_mm >= 0.0:
            raise ValueError("m_self_mm must be None or >= 0")

    @property
    def self_margin_mm(self) -> float:
        """Finger-finger margin of the self term: ``m_self_mm``, else ``m_mm``."""
        return float(self.m_mm if self.m_self_mm is None else self.m_self_mm)

    def alpha(self, segment: str | None) -> float:
        """``alpha_f`` (Tab. 5) of a segment kind; ``None`` or ``"palm"`` = palm-type pad."""
        return (
            self.alpha_palm
            if segment in (None, "palm")
            else {"proximal": self.alpha_proximal, "middle": self.alpha_middle, "distal": self.alpha_distal}[segment]
        )

    def object_weight(self, kind: str | None) -> float:
        """``w_obj`` of Eq. 12 for an object field of ``kind`` (``"pseudo"`` or ``"mesh"``)."""
        return (
            float(self.w_obj) if self.w_obj is not None else (self.w_obj_mesh if kind == "mesh" else self.w_obj_pseudo)
        )

    def replace(self, **changes: object) -> "SolverConfig":
        """A copy with some fields changed (``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, object]:
        """The settings as a plain dict (field name -> value)."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class FraxSettings:
    """Settings of the frax per-frame solver (presets in :func:`frax_settings`; see
    :mod:`emr.tasks.dexterous.solver` for the solve itself).
    """

    max_iters: int = 40
    tol: float = 1e-4
    cost_scale: float = 1e-4
    penalty: float = 1e9
    penalty_true: float = 1e9
    regularization: float = 1e-6
    damping: float = 1e-6
    margin_mm: float = 0.3
    near_mm: float = 1.0
    k_near: int = 32
    dt_min: float = 1.0 / 256
    qp_tol: float = 1e-5
    tr_shrink: float = 0.25
    tr_init: float = 0.5
    tr_t_m: float = 0.01
    tr_rot_rad: float = 0.1
    tr_joint_rad: float = 0.25
    stop_rel: float = 1e-3
    prior_wt: float = 40.0
    adapt_lo: float = 0.5
    adapt_hi: float = 1.0
    free_iters: int = 4
    active_pads: int = 8
    cull_k: int = 48
    cluster_size: int = 32
    polish: bool = False
    polish_iters: int = 4
    polish_t_m: float = 0.004
    polish_joint_rad: float = 0.05
    polish_wt: float = 0.0
    polish_wr: float = 3000.0
    polish_wj: float = 0.0
    polish_sg_window: int = 9
    object_parts_per_frame: int = 4
    object_parts_reach_m: float = 0.08
    free_wt: float = 0.0
    free_wr: float = 0.0
    free_wj: float = 0.0
    free_ramp: int = 10
    contact_wr: float = 0.0
    contact_wt: float = 0.0
    follow_cap: float = 0.0
    w_orient: float = 0.0
    orient_cos_lo: float = 0.5
    orient_cos_hi: float = 0.8
    cull_min: int = 0
    plane_buckets: bool = False
    lazy_merit: bool = False
    pad_clusters: int = 0
    init_source: str = "geometric"
    contact_wj: float = 0.0
    smooth_follow: float = 0.0
    prior_first: bool = False
    anchor_max_depth_mm: float = -1.0
    anchor_min_depth_mm: float = -1.0
    anchor_pull_mm: float = 1.5
    filter_frame: str = "world"
    filter_frame_window: int = 0
    filter_frame_follow: bool = False
    surface_iters: int = 0
    surface_tol_mm: float = 1.0
    surface_w_pen: float = 300.0
    surface_w_gap: float = 40.0
    surface_wt: float = 40.0
    surface_wt_bodies: float = -1.0
    surface_wr: float = 3000.0
    surface_wj: float = 1000.0
    surface_reach_mm: float = 4.0
    surface_k: int = 6
    surface_w_self: float = 100.0
    surface_sg_window: int = 9
    surface_passes: int = 2
    hard_delta_max_mm: float = -1.0
    surface_monotone: bool = False
    surface_skip_far_mm: float = -1.0
    surface_sample_frac: float = 1.0
    surface_nonzero_size: int = 0
    surface_smooth: str = "sg"
    surface_info_lambda: float = 1000.0
    surface_smooth_bodies: str = ""
    cavity_plug_mm: float = -1.0
    anchor_band_bodies: bool = False
    collision_geometry: str = "surface"
    keypoint_collision_geometry: str = ""
    keypoint_parts_per_link: int = 0
    keypoint_row_penalty: float = 0.0
    hard_eps_mm: float = -1.0
    surface_geometry: str = "mesh"
    anchor_geometry: str = ""
    parts_project_iters: int = 0
    parts_project_tol_mm: float = 0.60
    parts_project_wt: float = 30.0
    parts_project_wr: float = 3000.0
    parts_project_wj: float = 300.0
    parts_project_smooth: float = 1.0
    parts_project_info_lambda: float = 2000.0
    parts_project_w_gap: float = 20.0
    parts_project_passes: int = 2


FRAX_VARIANTS: tuple[str, ...] = ("fast", "surface", "surface_strict")
REMOVED_FRAX_SETTINGS: frozenset[str] = frozenset({"parts_project_sg_window"})


def frax_settings(variant: str = "fast") -> FraxSettings:
    """The frax presets."""
    if variant == "fast":
        return replace(
            FraxSettings(),
            polish=True,
            free_wt=100.0,
            free_wr=3000.0,
            free_wj=300.0,
            contact_wr=3000.0,
            contact_wt=10.0,
            follow_cap=1.2,
            cull_min=8,
            plane_buckets=True,
            lazy_merit=True,
            pad_clusters=8,
        )
    if variant == "surface":
        return replace(
            frax_settings("fast"),
            polish=False,
            init_source="keypoints",
            contact_wj=150.0,
            smooth_follow=1.0,
            filter_frame="object",
            filter_frame_window=9,
            filter_frame_follow=True,
            surface_wt=10.0,
            surface_wt_bodies=40.0,
            anchor_max_depth_mm=1.0,
            anchor_min_depth_mm=-1.0,
            surface_iters=4,
            surface_passes=1,
            cavity_plug_mm=0.0,
            cull_k=192,
            dt_min=1.0 / 32,
            surface_skip_far_mm=10.0,
            surface_sample_frac=0.5,
            surface_nonzero_size=1024,
            surface_smooth_bodies="info",
            surface_smooth="info",
            anchor_band_bodies=True,
            prior_first=True,
        )
    if variant == "surface_strict":
        return replace(
            frax_settings("surface"),
            anchor_max_depth_mm=0.0,
            anchor_min_depth_mm=0.0,
            surface_iters=8,
            surface_smooth="sg",
            anchor_band_bodies=False,
            filter_frame_window=0,
            filter_frame_follow=False,
            surface_wt=40.0,
            surface_wt_bodies=-1.0,
            surface_tol_mm=0.0,
            surface_w_pen=3000.0,
            hard_delta_max_mm=1.0,
            surface_monotone=True,
            dt_min=1.0 / 256,
            prior_first=False,
        )
    raise ValueError(f"unknown frax variant {variant!r}")


@dataclass(frozen=True)
class TaskConfig:
    """A dexterous task config: the objective (:class:`SolverConfig`) and the frax presets."""

    human: str
    robot: str
    objective: SolverConfig
    frax: dict[str, FraxSettings]
    default_variant: str = "fast"
    description: str = ""

    def settings(self, variant: str | None = None) -> FraxSettings:
        """The frax settings of ``variant`` (default: the config's ``default_variant``)."""
        return self.frax[variant or self.default_variant]


def task_config_dict(
    objective: SolverConfig,
    frax: dict[str, FraxSettings],
    *,
    human: str,
    robot: str,
    default_variant: str = "fast",
    description: str = "",
    thumb_map: str | None = None,
) -> dict[str, Any]:
    """JSON form of a task config (``thumb_map`` relative to the package config directory)."""
    return {
        "human": human,
        "robot": robot,
        "task": "dexterous",
        "description": description,
        "objective": {k: v for k, v in objective.to_dict().items() if k != "init_thumb_map"},
        "initializer": {"thumb_map": thumb_map},
        "frax": {"default_variant": default_variant, "variants": {k: dataclasses.asdict(v) for k, v in frax.items()}},
    }


def load_task_config(path: str | os.PathLike[str]) -> TaskConfig:
    """Read a JSON task config (``configs/dexterous/*.json``; see :func:`task_config_dict`)."""
    from emr.paths import CONFIG_DIR, REPO_ROOT

    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    over = dict(data.get("objective", {}))
    if unknown := set(over) - {f.name for f in dataclasses.fields(SolverConfig)}:
        raise ValueError(f"unknown objective fields {sorted(unknown)} in {p.name}")
    if (thumb := (data.get("initializer") or {}).get("thumb_map")) is not None:
        tp = (CONFIG_DIR / thumb).resolve()
        over["init_thumb_map"] = tp.relative_to(REPO_ROOT).as_posix() if tp.is_relative_to(REPO_ROOT) else str(tp)
    fx, known, variants = data.get("frax", {}), {f.name for f in dataclasses.fields(FraxSettings)}, {}
    for name, values in fx.get("variants", {}).items():
        if dropped := sorted(set(values) & REMOVED_FRAX_SETTINGS):
            warnings.warn(
                f"{p.name}: frax settings {dropped} in variant {name!r} are no longer used and are ignored",
                DeprecationWarning,
                stacklevel=2,
            )
            values = {k: v for k, v in values.items() if k not in REMOVED_FRAX_SETTINGS}
        if set(values) - known:
            raise ValueError(f"unknown frax settings {sorted(set(values) - known)} in variant {name!r}")
        variants[name] = replace(FraxSettings(), **values)
    return TaskConfig(
        human=str(data.get("human", "")),
        robot=str(data.get("robot", "")),
        objective=SolverConfig().replace(**over),
        frax=variants,
        default_variant=str(fx.get("default_variant", "fast")),
        description=str(data.get("description", "")),
    )


@dataclass(frozen=True)
class InteractionMeshSettings:
    """Settings of the keypoints + object mesh solver
    (:mod:`emr.tasks.dexterous.interaction_mesh`).
    """

    laplacian_weight: float = 500.0
    exp_decay_k: float = 30.0
    object_samples: int = 50
    sampler_seed: int = 0
    sampler_sigma: float = 0.010
    sampler_alpha: float = 30.0
    smooth_weight: float = 2.5
    reference_fps: float = 50.0
    warmup_weight: float = 1.0
    pose_prior_weight: float = 0.1
    wrist_t_weight: float = 100.0
    wrist_r_weight: float = 1.0
    wrist_t_limit: float = 0.05
    wrist_r_limit: float = 0.7853981633974483
    step_size: float = 0.1
    iters_first: int = 20
    iters: int = 10
    warmup_iters_first: int = 20
    warmup_iters: int = 0
    convergence: float = 2e-3
    qp_tol: float = 1e-7
    row_penalty: float = 1e4
    pen_tolerance: float = 1e-3
    pen_query: float = 0.05
    parts_per_link: int = 4
    samples_per_link: int = 256
    cluster_size: int = 16
    clusters_checked: int = 3
    rows_per_part: int = 4
    max_pen_rows: int = 96
    max_self_rows: int = 24
    exit_plane_depth: float = 0.25
    output_sg_window: int = 7
    output_sg_order: int = 3
    self_margin: float = 1e-3
    self_tolerance: float = 5e-4
    self_band: float = 0.015
    cavity_plug_mm: float = 0.0
    collision_geometry: str = "surface"
    topo_stride: int = 4
    topo_disp_tol: float = 0.015
    noncontact_stride: int = 1
    idle_bypass: bool = False
    idle_query: float = 0.05
    qp_ruiz: bool = True
    topology_stride: int = 1
    topology_span: int = 0
    wrist_band: float = 0.05
    wrist_margin: float = 0.0
    topology_disp_tol: float = 0.0
    iters_far: int = 0
    iters_smooth: int = 0
    iters_smooth_clean: int = 0
    smooth_disp_tol: float = 0.008
    # Opt-in (0 = off): the Laplacian rows of keypoints near the object are weighted
    # 1 + contact_weight * exp(-d / contact_sigma), d the distance (m) to the nearest object part, normalised per frame
    # (interaction_mesh.keypoint_row_weights).
    contact_weight: float = 0.0
    contact_sigma: float = 0.01

    @classmethod
    def fast(cls, **overrides: Any) -> "InteractionMeshSettings":
        """The ``keypoints_fast`` preset (HOI ``hand_first_fast``): fewer iterations, a looser convergence test, strided
        topology, idle hands without a solve and no Ruiz scaling.
        """
        return replace(
            cls(
                iters_first=14,
                iters=6,
                iters_far=2,
                iters_smooth=3,
                iters_smooth_clean=2,
                smooth_disp_tol=0.005,
                warmup_iters_first=12,
                convergence=2.5e-3,
                pen_query=0.040,
                topo_stride=4,
                topo_disp_tol=0.008,
                idle_bypass=True,
                qp_ruiz=False,
            ),
            **overrides,
        )

    def to_dict(self) -> dict:
        """The settings as a plain dict (field name -> value)."""
        return dict(self.__dict__)


__all__ = [
    "FRAX_VARIANTS",
    "REMOVED_FRAX_SETTINGS",
    "FraxSettings",
    "InteractionMeshSettings",
    "SolverConfig",
    "TaskConfig",
    "frax_settings",
    "load_task_config",
    "task_config_dict",
]
