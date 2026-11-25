"""Geometry utilities: rotations (torch), mesh queries, convex-hull SDF, capsule distances."""

from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from extreme_motion_retargeting.geometry.mesh import (
    point_mesh_distance,
    point_mesh_distance_torch,
    points_inside_mesh,
    sample_surface,
    sample_surface_spacing,
    solid_union,
    watertight_bodies,
    winding_number_torch,
)
from extreme_motion_retargeting.geometry.rotations import (
    axis_angle_chart_difference,
    axis_angle_nearest,
    axis_angle_to_matrix,
    invert_transform,
    make_transform,
    matrix_to_axis_angle,
    palm_frame_from_keypoints,
    rotation_difference_axis_angle,
    so3_exp,
    so3_log,
    transform_points,
)
from extreme_motion_retargeting.geometry.segments import point_segment_distance, segment_segment_distance

__all__ = [
    "ConvexHullSDF",
    "point_mesh_distance",
    "point_mesh_distance_torch",
    "points_inside_mesh",
    "sample_surface",
    "sample_surface_spacing",
    "solid_union",
    "watertight_bodies",
    "winding_number_torch",
    "axis_angle_chart_difference",
    "axis_angle_nearest",
    "axis_angle_to_matrix",
    "invert_transform",
    "make_transform",
    "matrix_to_axis_angle",
    "palm_frame_from_keypoints",
    "rotation_difference_axis_angle",
    "so3_exp",
    "so3_log",
    "transform_points",
    "point_segment_distance",
    "segment_segment_distance",
]
