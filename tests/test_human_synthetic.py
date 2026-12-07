"""Tests for extreme_motion_retargeting.human.synthetic (procedural hand and scripted grasp episodes)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from extreme_motion_retargeting.human.hand import compute_vertex_normals
from extreme_motion_retargeting.human.regions import FINGERS, NUM_REGIONS, REGION_INDEX, REGIONS
from extreme_motion_retargeting.human.synthetic import (
    PRESETS,
    AnalyticObject,
    HandShape,
    SyntheticEpisode,
    _inside_palm,
    _inside_tube,
    build_hand,
    contact_weights,
    make_episode,
)

HELD = ("hold", "lift", "hold_lifted", "lower")


@pytest.fixture(scope="module")
def hand():
    return build_hand()


@pytest.fixture(scope="module", params=sorted(PRESETS))
def episode(request) -> SyntheticEpisode:
    return make_episode(request.param, seed=0)


def test_hand_mesh(hand) -> None:
    v = hand.num_vertices
    assert 1500 <= v <= 3000
    assert hand.faces.min() >= 0 and hand.faces.max() < v
    np.testing.assert_allclose(hand.skin_weights.sum(axis=1), 1.0)
    counts = np.bincount(hand.vertex_region, minlength=NUM_REGIONS)
    assert counts.shape == (NUM_REGIONS,) and np.all(counts > 0), dict(zip(REGIONS, counts, strict=False))
    # Finger vertices carry their own finger's regions or (inside the palm) palm regions.
    for k in range(5):
        regions = set(hand.vertex_region[hand.vertex_finger == k])
        assert {3 * k, 3 * k + 1, 3 * k + 2} <= regions
        assert regions <= {3 * k, 3 * k + 1, 3 * k + 2, 15, 16, 17}


@pytest.mark.parametrize("seed", [None, 0, 1])
def test_no_buried_vertices(seed: int | None) -> None:
    # Regression: finger tubes used to start inside the palm block, so buried vertices took
    # part in contact averages. Every remaining vertex lies outside every other part.
    shape = HandShape() if seed is None else HandShape().scaled(np.random.default_rng(seed))
    h = build_hand(shape)
    rest_rot = shape.rest_rotations()
    v = h.rest_vertices
    assert not _inside_palm(shape, v[h.vertex_finger >= 0]).any()
    for k in range(5):
        assert not _inside_tube(shape, k, rest_rot[k], v[h.vertex_finger != k]).any()
    # Every vertex is referenced by a face (no isolated vertices with zero normals).
    assert np.array_equal(np.unique(h.faces), np.arange(h.num_vertices))


def test_hand_proportions(hand) -> None:
    _, kp = hand.pose(np.zeros((5, 4)))
    wrist_to_middle_tip = np.linalg.norm(kp[12] - kp[0])
    # About 35 mm shorter than the SHARPA Wave's 0.203 m wrist -> middle fingertip (App. C).
    assert 0.155 < wrist_to_middle_tip < 0.175


def test_normals_point_outward(hand) -> None:
    normals = compute_vertex_normals(hand.rest_vertices, hand.faces)
    radial = hand.rest_vertices - hand.vertex_axis_point
    outward = np.sum(normals * radial, axis=1) > 0
    assert outward[hand.vertex_finger >= 0].mean() > 0.97
    assert outward[hand.vertex_finger == -1].mean() > 0.99


def test_normals_outward_when_posed(hand) -> None:
    # Skin the cross-section centres with the same LBS weights as the surface.
    theta = np.deg2rad(np.array([[30, 20, 40, 30]] + [[70, 0, 90, 60]] * 4, dtype=float))
    verts, _ = hand.pose(theta)
    centres, _ = replace(hand, rest_vertices=hand.vertex_axis_point).pose(theta)
    normals = compute_vertex_normals(verts, hand.faces)
    outward = np.sum(normals * (verts - centres), axis=1) > 0
    assert outward[hand.vertex_finger >= 0].mean() > 0.95


def test_episode_shapes(episode: SyntheticEpisode) -> None:
    t, v = episode.weights.shape
    assert 60 <= t <= 120
    assert episode.hand.fps == 30.0
    assert episode.hand.vertices.shape == (t, v, 3)
    assert episode.object_poses.shape == (t, 4, 4)
    assert episode.joint_angles.shape == (t, 5, 4)
    assert episode.object_mesh.is_watertight
    np.testing.assert_allclose(np.linalg.norm(episode.hand.vertex_normals, axis=-1), 1.0)


def test_contact_on_expected_regions(episode: SyntheticEpisode) -> None:
    phase = np.asarray(episode.phases)
    held = np.isin(phase, HELD)
    d = episode.signed_distance
    for region in episode.meta["expected_regions"]:
        ids = episode.hand.vertex_region == REGION_INDEX[region]
        depth = d[held][:, ids].min(axis=1)
        assert np.all(depth <= 0.0005), f"{region} not in contact: {depth.max()}"
    contact = episode.region_contact()
    for region in episode.meta["expected_regions"]:
        assert contact[held, REGION_INDEX[region]].all()
    for finger in episode.meta["forbidden_fingers"]:
        finger_regions = [REGION_INDEX[f"{finger}_{s}"] for s in ("proximal", "middle", "distal")]
        ids = np.isin(episode.hand.vertex_region, finger_regions)
        assert not (episode.weights[:, ids] > 0).any(), f"{finger} touches the object"
    # Soft pad: no vertex goes deeper than a few millimetres into the object.
    assert d[held].min() > -0.004


def test_no_contact_during_approach_and_retreat(episode: SyntheticEpisode) -> None:
    for phase in ("approach", "retreat"):
        frames = episode.frames(phase)
        assert frames.size > 0
        assert not episode.weights[frames].any(), phase
        assert episode.signed_distance[frames].min() > 0.010


def test_object_moves_with_hand(episode: SyntheticEpisode) -> None:
    phase = np.asarray(episode.phases)
    held = np.nonzero(np.isin(phase, HELD))[0]
    rel = np.linalg.inv(episode.object_poses[held]) @ episode.wrist_poses[held]
    np.testing.assert_allclose(rel, np.broadcast_to(rel[0], rel.shape), atol=1e-9)
    lifted = episode.frames("hold_lifted")
    assert np.all(episode.object_poses[lifted, 2, 3] > episode.object_poses[0, 2, 3] + 0.05)
    before = np.nonzero(np.isin(phase, ("approach", "close")))[0]
    rest = np.broadcast_to(episode.object_poses[0], (before.size, 4, 4))
    np.testing.assert_allclose(episode.object_poses[before], rest)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_presets_robust_over_seeds(preset: str, seed: int) -> None:
    ep = make_episode(preset, seed=seed)
    held = np.isin(np.asarray(ep.phases), HELD)
    for region in ep.meta["expected_regions"]:
        ids = ep.hand.vertex_region == REGION_INDEX[region]
        assert ep.signed_distance[held][:, ids].min(axis=1).max() <= 0.0005, region
    for phase in ("approach", "retreat"):
        assert not ep.weights[ep.frames(phase)].any(), phase


def test_determinism_and_seed_variation() -> None:
    a = make_episode("tripod_sphere", seed=5)
    b = make_episode("tripod_sphere", seed=5)
    c = make_episode("tripod_sphere", seed=6)
    np.testing.assert_array_equal(a.hand.vertices, b.hand.vertices)
    np.testing.assert_array_equal(a.weights, b.weights)
    np.testing.assert_array_equal(a.object_poses, b.object_poses)
    assert a.meta == b.meta
    # Buried-vertex removal depends on the shape, so V may differ between seeds.
    assert a.hand.vertices.shape != c.hand.vertices.shape or not np.allclose(a.hand.vertices, c.hand.vertices)
    assert a.meta["object"]["size"] != c.meta["object"]["size"]
    assert a.meta["bone_lengths"] != c.meta["bone_lengths"]
    nominal = make_episode("tripod_sphere", seed=5, variation=0.0)
    np.testing.assert_allclose(nominal.meta["bone_lengths"], np.asarray(HandShape().lengths))


def test_pressure_mode() -> None:
    ep = make_episode("palm_press_box", seed=1, contact_mode="pressure")
    d, w = ep.signed_distance, ep.weights
    assert np.all(w >= 0)
    assert not w[d > 0.002].any()
    assert np.all(w[d < 0.0] > 1.0)
    np.testing.assert_allclose(w, contact_weights(d, "pressure"))
    hold = ep.frames("hold")
    palm = ep.hand.vertex_region == REGION_INDEX["palm"]
    assert w[hold][:, palm].max() > 1.0
    with pytest.raises(ValueError):
        contact_weights(d, "video")


def test_analytic_sdf_matches_mesh() -> None:
    rng = np.random.default_rng(0)
    objects = (
        AnalyticObject("sphere", (0.03,)),
        AnalyticObject("cylinder", (0.02, 0.1)),
        AnalyticObject("box", (0.05, 0.03, 0.02)),
    )
    for obj in objects:
        mesh = obj.mesh()
        pts = rng.uniform(-0.06, 0.06, (300, 3))
        sdf = obj.sdf(pts)
        inside = mesh.contains(pts)
        far = np.abs(sdf) > 0.001  # skip points on the faceted boundary
        np.testing.assert_array_equal(inside[far], sdf[far] < 0)


def test_unknown_preset() -> None:
    with pytest.raises(KeyError):
        make_episode("juggling")


def test_save_load_roundtrip(tmp_path) -> None:
    ep = make_episode("lateral_pinch_box", seed=2)
    path = tmp_path / "episode.npz"
    ep.save(path)
    loaded = SyntheticEpisode.load(path)
    np.testing.assert_array_equal(loaded.hand.vertices, ep.hand.vertices)
    np.testing.assert_array_equal(loaded.weights, ep.weights)
    np.testing.assert_array_equal(loaded.joint_angles, ep.joint_angles)
    assert loaded.meta == ep.meta and loaded.obj == ep.obj
    assert loaded.phases == ep.phases
    assert set(FINGERS) >= set(ep.meta["fingers_reaching_object"])


def _hold_depth(ep: SyntheticEpisode, region: str) -> float:
    ids = ep.hand.vertex_region == REGION_INDEX[region]
    return float(ep.signed_distance[ep.frames("hold")][:, ids].min())


def _hold_weight(ep: SyntheticEpisode, region: str) -> float:
    ids = ep.hand.vertex_region == REGION_INDEX[region]
    return float(ep.weights[ep.frames("hold")][:, ids].sum())


@pytest.mark.parametrize("seed", range(5))
def test_lateral_pinch_presses_thumb_pad_on_index_middle(seed: int) -> None:
    # Regression: the thumb used to land on its IP side and the card pressed index_proximal
    # as hard as index_middle.
    ep = make_episode("lateral_pinch_box", seed=seed, contact_mode="pressure")
    thumb = [f"thumb_{s}" for s in ("proximal", "middle", "distal")]
    index = [f"index_{s}" for s in ("proximal", "middle", "distal")]
    assert min(thumb, key=lambda r: _hold_depth(ep, r)) == "thumb_distal"
    assert max(thumb, key=lambda r: _hold_weight(ep, r)) == "thumb_distal"
    assert min(index, key=lambda r: _hold_depth(ep, r)) == "index_middle"
    assert max(index, key=lambda r: _hold_weight(ep, r)) == "index_middle"


def test_power_grasp_wraps_all_phalanges() -> None:
    # Regression: the synergy closure stopped at the first distal contact, so proximal and
    # middle phalanges carried no pressure weight.
    ep = make_episode("power_cylinder", seed=0, contact_mode="pressure")
    for finger in FINGERS[1:]:
        for seg in ("proximal", "middle", "distal"):
            assert f"{finger}_{seg}" in ep.meta["expected_regions"]
            assert _hold_weight(ep, f"{finger}_{seg}") > 0.0, (finger, seg)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_meta_squeeze_is_the_applied_depth(preset: str) -> None:
    # Regression: meta["squeeze"] used to list unused draws instead of the applied depths.
    ep = make_episode(preset, seed=1)
    squeeze = ep.meta["squeeze"]
    assert len(squeeze) == 5
    assert np.asarray(ep.meta["closure"]).shape == (5, 4)
    seat = np.isin(ep.hand.vertex_region, [REGION_INDEX[r] for r in ("palm", "upper_palm", "pinky_base")])
    if preset in ("power_cylinder", "palm_press_box"):
        seat |= ep.hand.vertex_region == REGION_INDEX["thumb_proximal"]
    hold = ep.frames("hold")
    for k, finger in enumerate(FINGERS):
        if squeeze[k] is None:
            continue
        assert 0.001 <= squeeze[k] <= 0.002
        ids = np.isin(ep.hand.vertex_region, [3 * k, 3 * k + 1, 3 * k + 2]) & ~seat
        np.testing.assert_allclose(ep.signed_distance[hold][:, ids].min(), -squeeze[k], atol=2e-5, err_msg=finger)
    if preset == "tripod_sphere":  # ring and pinky have a fixed closure off the object
        assert squeeze[3] is None and squeeze[4] is None
    if preset == "lateral_pinch_box":
        assert squeeze[1] is not None and all(squeeze[k] is None for k in (2, 3, 4))
    palm = ep.meta["palm_squeeze"]
    assert (palm is None) == (preset in ("tripod_sphere", "lateral_pinch_box"))
