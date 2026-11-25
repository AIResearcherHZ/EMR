"""Contact sources (App. A data sources)."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.contact.sources import (
    DEFAULT_PROXIMITY_THRESHOLD,
    GRAB_PROXIMITY_THRESHOLD,
    ContactSource,
    PrecomputedContact,
    ProximityContact,
)
from extreme_motion_retargeting.human.synthetic import make_episode


@pytest.fixture(scope="module")
def pinch_episode():
    return make_episode("lateral_pinch_box", seed=1, contact_mode="binary")


def test_precomputed_contact(pinch_episode) -> None:
    hand = pinch_episode.hand
    src = PrecomputedContact(pinch_episode.weights)
    assert isinstance(src, ContactSource) and src.kind == "video"
    w = src.vertex_weights(hand)
    np.testing.assert_array_equal(w, pinch_episode.weights)
    w[:] = -1.0  # a copy: the source is not modified
    assert (src.weights >= 0).all()
    with pytest.raises(ValueError):
        PrecomputedContact(-np.ones((2, 3)))
    with pytest.raises(ValueError):
        PrecomputedContact(np.ones((2, 3)), kind="sonar")
    with pytest.raises(ValueError):
        PrecomputedContact(np.ones((2, 3))).vertex_weights(hand)


def test_proximity_matches_analytic_distance(pinch_episode) -> None:
    """The box mesh is exact, so mesh distances equal the analytic SDF of the generator."""
    ep = pinch_episode
    src = ProximityContact(ep.object_mesh, ep.object_poses)
    assert isinstance(src, ContactSource) and src.kind == "proximity"
    sd = src.signed_distance(ep.hand)
    finite = np.isfinite(sd)
    assert finite.any()
    np.testing.assert_allclose(sd[finite], ep.signed_distance[finite], atol=1e-7)
    assert np.all(ep.signed_distance[~finite] > src.threshold)
    np.testing.assert_array_equal(src.vertex_weights(ep.hand), ep.weights)  # same 10 mm rule


def test_proximity_chunking_does_not_change_distances(pinch_episode, monkeypatch) -> None:
    import extreme_motion_retargeting.contact.sources as sources

    ep = pinch_episode
    src = ProximityContact(ep.object_mesh, ep.object_poses)
    whole = src.signed_distance(ep.hand)
    monkeypatch.setattr(sources, "_QUERY_CHUNK", 97)  # many chunks, last one partial
    np.testing.assert_array_equal(src.signed_distance(ep.hand), whole)


def test_proximity_static_world_mesh(pinch_episode) -> None:
    ep = pinch_episode
    t = int(ep.frames("hold")[0])
    hand = ep.hand
    world_mesh = ep.object_mesh_world(t)
    src = ProximityContact(world_mesh, None, threshold=0.004)
    w = src.vertex_weights(hand)
    np.testing.assert_array_equal(w[t], (ep.signed_distance[t] <= 0.004).astype(float))
    with pytest.raises(ValueError):
        ProximityContact(world_mesh, np.eye(4)[None].repeat(3, 0)).vertex_weights(hand)


def test_grab_rule(pinch_episode) -> None:
    """App. I: GRAB contact probability 1 - d / 9 mm thresholded at 0.5, i.e. d <= 4.5 mm."""
    ep = pinch_episode
    assert DEFAULT_PROXIMITY_THRESHOLD == 0.010  # HACO labelling rule (Sec. 3.2)
    assert 1.0 - GRAB_PROXIMITY_THRESHOLD / 0.009 == pytest.approx(0.5)
    src = ProximityContact.grab(ep.object_mesh, ep.object_poses)
    assert src.threshold == GRAB_PROXIMITY_THRESHOLD and src.kind == "proximity"
    w = src.vertex_weights(ep.hand)
    np.testing.assert_array_equal(w, (ep.signed_distance <= GRAB_PROXIMITY_THRESHOLD).astype(float))
    assert 0 < w.sum() < ep.weights.sum()


def test_proximity_overlapping_watertight_shells() -> None:
    """A vertex inside two overlapping shells is inside, at its depth below the union."""
    from types import SimpleNamespace

    import trimesh

    b1 = trimesh.creation.box((0.04, 0.04, 0.04))
    b2 = trimesh.creation.box((0.04, 0.04, 0.04)).apply_translation((0.02, 0.0, 0.0))
    mesh = trimesh.util.concatenate([b1, b2])
    assert mesh.is_watertight and mesh.body_count == 2
    verts = np.array([[[0.01, 0.0, 0.0], [-0.015, 0.0, 0.0], [0.035, 0.0, 0.0], [0.044, 0.0, 0.0],
                       [0.05, 0.0, 0.0]]])
    hand = SimpleNamespace(vertices=verts, num_frames=1, num_vertices=5)  # duck-typed hand
    src = ProximityContact.grab(mesh)  # 4.5 mm rule
    # The last vertex is beyond the bounding box + threshold: reported as +inf.
    np.testing.assert_allclose(src.signed_distance(hand), [[-0.02, -0.005, -0.005, 0.004, np.inf]], atol=1e-8)
    np.testing.assert_array_equal(src.vertex_weights(hand), [[1.0, 1.0, 1.0, 1.0, 0.0]])
