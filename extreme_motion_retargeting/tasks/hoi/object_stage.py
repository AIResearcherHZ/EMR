"""Object placement and blends (moved to ``tasks/hoi/object_model.py``; this module keeps the former import
path)."""

from extreme_motion_retargeting.tasks.hoi.object_model import (  # noqa: F401
    _HULL_POINTS,
    _VERTEX_TREES,
    blend_rotations,
    contact_blend,
    distance_blend,
    hand_object_distance,
    hull_points,
    human_leg,
    lowest_points,
    lowest_vertices,
    moved,
    place_object,
    rest_hold,
    smooth_off_contact,
    smooth_poses,
    support_heights,
    support_lift,
    vertex_tree,
)
