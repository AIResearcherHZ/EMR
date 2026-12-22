"""The object of a clip as distance grids, with the inside of open containers made solid."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import binary_dilation, map_coordinates

INSERTED_M, FINGER_M = 10e-3, 20e-3
INSERTED_S = 1.0
AWAY_M = 1e3


@dataclass(frozen=True)
class SceneBody:
    """A rigid body the hand must stay out of: its distance ``grid`` (``ObjectSDFGrid``) of the ``mesh`` united with the
    ``solid`` (``FilledSolid``) that fills it, if any.
    """

    mesh: trimesh.Trimesh
    poses: np.ndarray
    grid: Any
    solid: Any = None


def _filled_grid(grid: Any, solid: Any) -> Any:
    """``grid`` united with the whole ``solid``: seconds to compute, so kept in the derived-array cache."""
    from emr.array_cache import array_key, cached_arrays
    from emr.tasks.dexterous.object_parts import plug_signed_distance
    from emr.tasks.dexterous.pipeline import united

    parts = (grid.values, grid.origin, float(grid.spacing), np.packbits(solid.filled), solid.origin, float(solid.pitch))
    key = array_key(plug_signed_distance, *(np.asarray(p) for p in parts))
    values = cached_arrays("filled_grid", key, lambda: {"values": united(grid, solid, 0.0, True).values})["values"]
    return replace(grid, values=values)


def object_scene(
    bodies: Sequence[Any],
    hand_vertices: np.ndarray,
    fps: float = 30.0,
    cache_dir: str | os.PathLike[str] | None = None,
) -> list[SceneBody]:
    """The object's rigid ``bodies`` (``emr.datasets.bodies.RigidBody``) as the hand ``[T, V, 3]`` meets them.

    An open container is filled, so a finger through its thin wall has to leave the way it came. Around fingers that
    reach in through the opening the filling is removed, and ``INSERTED_S`` before and after that it is only as full as
    then; at other times it is whole. A finger is inside, not through the wall, when a vertex is ``INSERTED_M`` from the
    wall (one that pierced it shows at most its tip, up to 8 mm on GRAB's cups, mugs and glasses); ``FINGER_M`` around
    that vertex clears the whole finger.
    """
    from emr.eval.grab_bench import default_cache_dir, scoring_solid
    from emr.geometry.cavity import DEFAULT_MIN_CAVITY_RATIO, hand_free_solid
    from emr.human.penetration_fix import ObjectSDFGrid
    from emr.tasks.dexterous.pipeline import united

    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    scene = []
    for body in bodies:
        shell = SceneBody(body.mesh, body.poses, ObjectSDFGrid.cached(body.mesh, root / "sdf"))
        full = scoring_solid(body.mesh, root, label=body.name)
        if full.cavity_ratio < DEFAULT_MIN_CAVITY_RATIO:
            scene.append(shell)
            continue
        whole = SceneBody(body.mesh, body.poses, _filled_grid(shell.grid, full), full)
        free, _ = hand_free_solid(
            full, body.mesh, hand_vertices, seed_m=INSERTED_M, radius_m=FINGER_M, object_poses=body.poses
        )
        if free is full:
            scene.append(whole)
            continue
        scene.append(SceneBody(body.mesh, body.poses, united(shell.grid, free, 0.0, False), free))
        in_container = grid_distance([whole], hand_vertices) < 0.0
        inserted = (in_container & (grid_distance([shell], hand_vertices) >= INSERTED_M)).any(1)
        near = binary_dilation(inserted, iterations=max(1, round(INSERTED_S * fps)))
        if not near.all():
            poses = body.poses.copy()
            poses[near, :3, 3] += AWAY_M
            scene.append(SceneBody(body.mesh, poses, whole.grid, full))
    return scene


def grid_distance(scene: Sequence[SceneBody], points: np.ndarray) -> np.ndarray:
    """Signed distance (m) ``[T, N]`` of world points ``[T, N, 3]`` to the nearest body, read from the grids."""
    out = np.full(points.shape[:2], np.inf)
    for body in scene:
        R, p = body.poses[:, :3, :3], body.poses[:, None, :3, 3]
        node = ((points - p) @ R - body.grid.origin) / body.grid.spacing
        d = map_coordinates(body.grid.values, node.reshape(-1, 3).T, order=1, mode="nearest")
        out = np.minimum(out, d.reshape(out.shape))
    return out


__all__ = ["SceneBody", "grid_distance", "object_scene"]
