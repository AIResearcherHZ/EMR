"""Unified hand-contact representation: contact force targets per region (Sec. 3.1, App. A).

* :mod:`~extreme_motion_retargeting.contact.sources`: per-vertex contact weights from a demonstration source.
* :mod:`~extreme_motion_retargeting.contact.anchors`: :class:`ContactAnchors` and :func:`extract_anchors`
  (App. A steps i-iii).
* :mod:`~extreme_motion_retargeting.contact.postprocess`: blink removal, onset synchronization, video pre-roll.
* :mod:`~extreme_motion_retargeting.contact.force_balance`: forces in newtons (grasp balance or pressure).
* :mod:`~extreme_motion_retargeting.contact.pipeline`: :func:`anchors_from_source`, all of the above in order.
"""

from extreme_motion_retargeting.contact.anchors import (
    DEFAULT_SMOOTH_WINDOW,
    ContactAnchors,
    extract_anchors,
    region_activity,
    region_charts,
    region_faces,
    snap_to_region,
)
from extreme_motion_retargeting.contact.force_balance import (
    BalanceConfig,
    balance_forces,
    force_weighted_centroid,
    net_wrench,
    nonnegative_lsq,
    pressure_forces,
)
from extreme_motion_retargeting.contact.pipeline import ContactPipelineConfig, anchors_from_source
from extreme_motion_retargeting.contact.postprocess import (
    PostprocessConfig,
    apply_pre_roll,
    postprocess_activity,
    postprocess_anchors,
    remove_blinks,
    synchronize_onsets,
)
from extreme_motion_retargeting.contact.sources import (
    DEFAULT_PROXIMITY_THRESHOLD,
    GRAB_PROXIMITY_THRESHOLD,
    ContactSource,
    PrecomputedContact,
    ProximityContact,
    SourceKind,
)

__all__ = [
    "DEFAULT_PROXIMITY_THRESHOLD",
    "DEFAULT_SMOOTH_WINDOW",
    "GRAB_PROXIMITY_THRESHOLD",
    "BalanceConfig",
    "ContactAnchors",
    "ContactPipelineConfig",
    "ContactSource",
    "PostprocessConfig",
    "PrecomputedContact",
    "ProximityContact",
    "SourceKind",
    "anchors_from_source",
    "apply_pre_roll",
    "balance_forces",
    "extract_anchors",
    "force_weighted_centroid",
    "net_wrench",
    "nonnegative_lsq",
    "postprocess_activity",
    "postprocess_anchors",
    "pressure_forces",
    "region_activity",
    "region_charts",
    "region_faces",
    "remove_blinks",
    "snap_to_region",
    "synchronize_onsets",
]
