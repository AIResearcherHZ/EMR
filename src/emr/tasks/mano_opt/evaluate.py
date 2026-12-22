"""Before / after metrics of a corrected MANO episode."""

from __future__ import annotations

from typing import Any

import numpy as np

from emr.datasets.bodies import object_bodies
from emr.eval.metrics import DELTA_C, bodies_penetration_per_frame, penetration_volume_per_frame
from emr.human.regions import NUM_REGIONS
from emr.tasks.mano_opt.scene import grid_distance, object_scene

FLIP_MIN_STEP_M = 2e-4


def acceleration_rms(keypoints: np.ndarray, fps: float) -> float:
    """RMS keypoint acceleration (m/s^2) of ``[T, K, 3]``."""
    return (
        float(np.sqrt(np.mean(np.sum(np.diff(keypoints, 2, axis=0) ** 2, -1))) * fps**2) if len(keypoints) > 2 else 0.0
    )


def velocity_flips(keypoints: np.ndarray) -> float:
    """Share of keypoint steps that reverse the previous one (both longer than ``FLIP_MIN_STEP_M``)."""
    step = np.diff(keypoints, axis=0)
    a, b = step[:-1], step[1:]
    moving = np.minimum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)) > FLIP_MIN_STEP_M
    return float(np.mean(np.sum(a * b, -1)[moving] < 0.0)) if moving.any() else 0.0


def _spread(x: np.ndarray, scale: float) -> dict[str, float]:
    return {"median": scale * float(np.median(x)), "p95": scale * float(np.quantile(x, 0.95)), "max": scale * x.max()}


def _region_contacts(contact: np.ndarray, region: np.ndarray) -> np.ndarray:
    return np.stack([contact[:, region == r].any(1) for r in range(NUM_REGIONS)], 1)


def evaluate_mano_opt(before: Any, after: Any, cache_dir: Any = None) -> dict[str, Any]:
    """Metrics of the episode ``after`` a correction against the one ``before`` it (same frames and object).

    ``pen_max_mm``: the deepest hand vertex per frame, against the object with its containers filled (a fingertip
    through a thin wall counts to its way out); ``pen_wall_mm``: against the bare mesh; ``pen_vol_cm3``: exact mesh
    intersection volume; ``contact_retention_pct``: palmar vertices within 2 mm of the object before that still are, and
    ``region_retention_pct`` the same for (frame, hand region) pairs; ``v2v_mm`` / ``mpjpe_mm``: mean vertex and
    keypoint displacement; ``accel_rms`` in m/s^2; ``vel_flip_pct``: keypoint steps that reverse direction.
    """
    bodies, hands = object_bodies(before), {"before": before.hand, "after": after.hand}
    scene = object_scene(bodies, before.hand.vertices, before.hand.fps, cache_dir)
    out: dict[str, Any] = {k: {} for k in ("pen_max_mm", "pen_wall_mm", "pen_vol_cm3", "accel_rms", "vel_flip_pct")}
    contact = {}
    for name, hand in hands.items():
        depth, wall, _ = bodies_penetration_per_frame(hand.vertices, scene, [b.solid for b in scene])
        out["pen_max_mm"][name], out["pen_wall_mm"][name] = _spread(depth, 1e3), _spread(wall, 1e3)
        out["pen_vol_cm3"][name] = _spread(penetration_volume_per_frame(hand.vertices, hand.faces, bodies), 1e6)
        out["accel_rms"][name] = acceleration_rms(hand.keypoints, hand.fps)
        out["vel_flip_pct"][name] = 100.0 * velocity_flips(hand.keypoints)
        contact[name] = (grid_distance(scene, hand.vertices) <= DELTA_C) & before.hand.vertex_palmar
    regions = {k: _region_contacts(c, before.hand.vertex_region) for k, c in contact.items()}
    for key, c in (("contact_retention_pct", contact), ("region_retention_pct", regions)):
        kept = np.sum(c["before"] & c["after"])
        out[key] = 100.0 * float(kept / total) if (total := np.sum(c["before"])) else 100.0
    for key, field in (("v2v_mm", "vertices"), ("mpjpe_mm", "keypoints")):
        moved = getattr(after.hand, field) - getattr(before.hand, field)
        out[key] = 1e3 * float(np.linalg.norm(moved, axis=-1).mean())
    return out


__all__ = ["evaluate_mano_opt"]
