"""Unified hand-contact representation: contact force targets per region (Sec. 3.1, App. A)."""

from emr.contact.anchors import (
    DEFAULT_SMOOTH_WINDOW,
    ContactAnchors,
    extract_anchors,
    region_activity,
    region_charts,
    region_faces,
    snap_to_region,
)
from emr.contact.force_balance import (
    BalanceConfig,
    balance_forces,
    force_weighted_centroid,
    net_wrench,
    nonnegative_lsq,
    pressure_forces,
)
from emr.contact.pipeline import ContactPipelineConfig, anchors_from_source
from emr.contact.postprocess import (
    PostprocessConfig,
    apply_pre_roll,
    postprocess_activity,
    postprocess_anchors,
    remove_blinks,
    synchronize_onsets,
)
from emr.contact.sources import (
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
