"""Evaluation: the scorers every method is graded by.

* :mod:`~extreme_motion_retargeting.eval.metrics` (re-exported here): the contact-fidelity metrics of
  App. G (Eqs. 15-18) and Tab. 1 / Tab. 6-8 reporting; :mod:`~extreme_motion_retargeting.eval.bench`
  and :mod:`~extreme_motion_retargeting.eval.grab_bench` run them on bench clips (dexterous);
* :mod:`~extreme_motion_retargeting.eval.locomotion` with the MuJoCo models of
  :mod:`~extreme_motion_retargeting.eval.robot_model` (locomotion);
* :mod:`~extreme_motion_retargeting.eval.hoi` (human-object interaction);
* :mod:`~extreme_motion_retargeting.eval.formats`: the method-agnostic result format.
"""

from extreme_motion_retargeting.eval.metrics import (
    CONE_DEG,
    DELTA_C,
    PALM_LABEL,
    TABLE_ROWS,
    AnchorFrameRecords,
    ClipMetrics,
    aggregate,
    combine_beds,
    evaluate_trajectory,
    format_table,
    link_visual_watertight,
    penetration_from_field,
    penetration_per_frame,
)

__all__ = [
    "CONE_DEG",
    "DELTA_C",
    "PALM_LABEL",
    "TABLE_ROWS",
    "AnchorFrameRecords",
    "ClipMetrics",
    "aggregate",
    "combine_beds",
    "evaluate_trajectory",
    "format_table",
    "link_visual_watertight",
    "penetration_from_field",
    "penetration_per_frame",
]
