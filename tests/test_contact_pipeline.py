"""End to end: synthetic episodes -> contact force targets (Sec. 3.1, App. A)."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.contact import (
    ContactPipelineConfig,
    PostprocessConfig,
    PrecomputedContact,
    anchors_from_source,
)
from extreme_motion_retargeting.geometry.mesh import point_mesh_distance
from extreme_motion_retargeting.human.regions import FINGER_REGIONS, region_finger
from extreme_motion_retargeting.human.synthetic import PRESETS, make_episode

HELD_PHASES = ("hold", "lift", "hold_lifted", "lower")
CASES = [(p, "binary", "video") for p in PRESETS] + [(p, "pressure", "pressure") for p in PRESETS]


def _sdf_gradient(ep, t: np.ndarray, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Finite-difference gradient of the object SDF at world points ``x[N, 3]`` of frames ``t``."""
    inv = np.linalg.inv(ep.object_poses[t])
    local = np.einsum("nij,nj->ni", inv[:, :3, :3], x) + inv[:, :3, 3]
    grad = np.stack(
        [(ep.obj.sdf(local + h * e) - ep.obj.sdf(local - h * e)) / (2 * h) for e in np.eye(3)], -1
    )
    return np.einsum("nij,nj->ni", ep.object_poses[t, :3, :3], grad)  # back to world


@pytest.mark.parametrize(("preset", "mode", "kind"), CASES)
def test_synthetic_episode_anchors(preset: str, mode: str, kind: str) -> None:
    ep = make_episode(preset, seed=0, contact_mode=mode)
    anchors = anchors_from_source(ep.hand, PrecomputedContact(ep.weights, kind))
    phases = np.asarray(ep.phases)
    held = np.isin(phases, HELD_PHASES)
    cols = {n: anchors.region_index(n) for n in anchors.region_names}

    # Every expected region carries an anchor on every held frame.
    for name in ep.meta["expected_regions"]:
        assert anchors.active[held, cols[name]].all(), name
    # No anchor before the grasp (approach, minus the video pre-roll) or after the release.
    pre_roll = PostprocessConfig.for_source(kind).frames(ep.hand.fps)["pre_roll"]
    approach = np.nonzero(phases == "approach")[0]
    assert not anchors.active[approach[: approach.size - pre_roll]].any()
    assert not anchors.active[phases == "retreat"].any()
    # Fingers that never touch the object carry no anchor.
    for name in anchors.region_names:
        if region_finger(name) in ep.meta["forbidden_fingers"]:
            assert not anchors.active[:, cols[name]].any(), name

    # Forces are in newtons, non-negative, at the nominal scale for force-free sources.
    assert anchors.meta["force_unit"] == "N" and anchors.meta["source_kind"] == kind
    assert np.all(anchors.F >= 0) and np.isfinite(anchors.F).all()
    if kind == "video":
        assert 1.0 < anchors.F[anchors.active].mean() < 5.0
        assert anchors.meta["balance"]["net_force_after"] < anchors.meta["balance"]["net_force_before"]

    # Anchors lie on the hand surface; their push direction points into the object.
    t_idx, r_idx = np.nonzero(anchors.active & held[:, None])
    for t in np.unique(t_idx)[::15]:
        sel = t_idx == t
        dist, _, _ = point_mesh_distance(anchors.c[t, r_idx[sel]], ep.hand.vertices[t], ep.hand.faces)
        assert dist.max() < 1e-6
    expected = np.isin(np.array(anchors.region_names)[r_idx], ep.meta["expected_regions"])
    t_e, r_e = t_idx[expected], r_idx[expected]
    grad = _sdf_gradient(ep, t_e, anchors.c[t_e, r_e])
    cos = -np.sum(anchors.d[t_e, r_e] * grad, axis=-1) / np.linalg.norm(grad, axis=-1)
    # Binary 10 mm masks wrap around the finger, which tilts the mean normal (App. A uses
    # it unchanged); pressure patches are tight.
    max_angle = 60.0 if mode == "binary" else 30.0
    assert np.median(cos) > np.cos(np.deg2rad(max_angle)), np.median(cos)
    assert np.mean(cos > 0) > 0.95


def test_pipeline_without_postprocess_matches_raw_contact() -> None:
    """With the clean-up disabled, activity equals 'some vertex of the region has weight > 0'."""
    ep = make_episode("tripod_sphere", seed=2, contact_mode="binary")
    off = PostprocessConfig(min_on=0.0, min_off=0.0, onset_sync=0.0, pre_roll=0.0)
    anchors = anchors_from_source(ep.hand, PrecomputedContact(ep.weights), ContactPipelineConfig(postprocess=off))
    np.testing.assert_array_equal(anchors.active, ep.region_contact())
    assert set(anchors.region_names[: len(FINGER_REGIONS)]) == set(FINGER_REGIONS)
