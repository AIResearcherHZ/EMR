"""Source -> contact force targets, end to end (Sec. 3.1, App. A).

``anchors_from_source`` chains the App. A steps: per-vertex weights from a
:class:`~extreme_motion_retargeting.contact.sources.ContactSource`, contact clean-up of the measured region
activity (blinks, onset synchronization, video pre-roll), anchor extraction (steps i-iii) over
the cleaned contact segments, and force synthesis (grasp balance for video / proximity
sources, calibrated pressure for glove sources).

ASSUMPTION: the clean-up runs before smoothing and force synthesis (App. A lists it last), so
that the step (ii) moving average acts on whole cleaned contact segments (not on the pieces
between dropouts) and the grasp balance sees the final contact set.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from extreme_motion_retargeting.contact.anchors import DEFAULT_SMOOTH_WINDOW, ContactAnchors, extract_anchors, region_activity
from extreme_motion_retargeting.contact.force_balance import DEFAULT_PRESSURE_SCALE, BalanceConfig, balance_forces, pressure_forces
from extreme_motion_retargeting.contact.postprocess import PostprocessConfig, postprocess_activity
from extreme_motion_retargeting.contact.sources import ContactSource
from extreme_motion_retargeting.human.hand import HumanHandSequence


@dataclass(frozen=True)
class ContactPipelineConfig:
    """Settings of :func:`anchors_from_source`.

    Attributes:
        smooth_window: App. A step (ii) moving-average length.
        min_weight: patch weight above which a region is active.
        postprocess: clean-up durations; ``None`` uses ``PostprocessConfig.for_source``.
        balance: grasp-balance weights (video / proximity sources).
        pressure_scale: glove calibration (pressure sources).
    """

    smooth_window: int = DEFAULT_SMOOTH_WINDOW
    min_weight: float = 0.0
    postprocess: PostprocessConfig | None = None
    balance: BalanceConfig = field(default_factory=BalanceConfig)
    pressure_scale: float = DEFAULT_PRESSURE_SCALE


def anchors_from_source(
    hand: HumanHandSequence,
    source: ContactSource,
    config: ContactPipelineConfig | None = None,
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
    if source.kind == "pressure":
        anchors = pressure_forces(anchors, scale=config.pressure_scale)
    else:
        anchors = balance_forces(anchors, config=config.balance)
    return replace(anchors, meta={**anchors.meta, "source_kind": source.kind})


__all__ = ["ContactPipelineConfig", "anchors_from_source"]
