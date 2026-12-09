"""End-to-end contact source to calibrated force anchors pipeline (CARD Sec. 3.1, App. A)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from extreme_motion_retargeting.contact.anchors import (
    DEFAULT_SMOOTH_WINDOW,
    ContactAnchors,
    extract_anchors,
    region_activity,
)
from extreme_motion_retargeting.contact.force_balance import (
    DEFAULT_PRESSURE_SCALE,
    BalanceConfig,
    balance_forces,
    pressure_forces,
)
from extreme_motion_retargeting.contact.postprocess import PostprocessConfig, postprocess_activity
from extreme_motion_retargeting.contact.sources import ContactSource
from extreme_motion_retargeting.human.hand import HumanHandSequence


@dataclass(frozen=True)
class ContactPipelineConfig:
    """Settings of :func:`anchors_from_source`."""

    smooth_window: int = DEFAULT_SMOOTH_WINDOW
    min_weight: float = 0.0
    postprocess: PostprocessConfig | None = None
    balance: BalanceConfig = field(default_factory=BalanceConfig)
    pressure_scale: float = DEFAULT_PRESSURE_SCALE


def anchors_from_source(
    hand: HumanHandSequence, source: ContactSource, config: ContactPipelineConfig | None = None
) -> ContactAnchors:
    """Contact force targets (forces in newtons) of ``hand`` from ``source``."""
    config = config or ContactPipelineConfig()
    weights = source.vertex_weights(hand)
    clean = config.postprocess or PostprocessConfig.for_source(source.kind)
    active = postprocess_activity(region_activity(hand, weights, config.min_weight), hand.fps, clean)
    anchors = extract_anchors(
        hand, weights, smooth_window=config.smooth_window, min_weight=config.min_weight, active=active
    )
    anchors = replace(anchors, meta={**anchors.meta, "postprocess": clean.to_dict()})
    anchors = (
        pressure_forces(anchors, scale=config.pressure_scale)
        if source.kind == "pressure"
        else balance_forces(anchors, config=config.balance)
    )
    return replace(anchors, meta={**anchors.meta, "source_kind": source.kind})


__all__ = ["ContactPipelineConfig", "anchors_from_source"]
