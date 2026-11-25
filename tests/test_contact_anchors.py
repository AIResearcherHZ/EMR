"""Anchor extraction (Sec. 3.1, App. A steps i-iii) on hand-made patches."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.contact.anchors import ContactAnchors, extract_anchors, region_activity, region_charts
from extreme_motion_retargeting.contact.postprocess import PostprocessConfig, postprocess_activity, postprocess_anchors
from extreme_motion_retargeting.geometry.mesh import point_mesh_distance
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import REGION_INDEX, REGIONS

LENGTH = 0.030  # tube along +x from the index DIP (x = 0) to the TIP (x = LENGTH)
RADIUS = 0.008
N_LEN = 31  # 1 mm axial spacing
N_RING = 48
REGION = REGION_INDEX["index_distal"]


def tube_hand(num_frames: int = 1, offsets: np.ndarray | None = None) -> HumanHandSequence:
    """A faceted tube labelled ``index_distal`` whose pad (palmar) side faces +z.

    The ring is rotated by half a step so that a facet (not a vertex) faces +z: the
    closest-point snap of a point below the pad centre then lands exactly on (x, 0, z_face).
    ``offsets[T, 3]`` translates the whole hand per frame.
    """
    xs = np.linspace(0.0, LENGTH, N_LEN)
    phi = 2.0 * np.pi * (np.arange(N_RING) + 0.5) / N_RING
    ring_n = np.stack([np.zeros(N_RING), np.sin(phi), np.cos(phi)], axis=1)
    verts = (xs[:, None, None] * np.array([1.0, 0.0, 0.0]) + RADIUS * ring_n[None]).reshape(-1, 3)
    normals = np.broadcast_to(ring_n, (N_LEN, N_RING, 3)).reshape(-1, 3)
    i, k = np.meshgrid(np.arange(N_LEN - 1), np.arange(N_RING), indexing="ij")
    a, b = i * N_RING + k, i * N_RING + (k + 1) % N_RING
    faces = np.concatenate(
        [np.stack([a, a + N_RING, b + N_RING], -1), np.stack([a, b + N_RING, b], -1)]
    ).reshape(-1, 3)

    rng = np.random.default_rng(0)
    kp = rng.uniform(-0.1, 0.1, (21, 3))
    kp[0] = (-0.10, 0.0, 0.0)  # wrist
    kp[9] = (-0.02, 0.0, 0.0)  # middle MCP: palm frame f = +x
    kp[5] = (-0.02, -0.02, 0.0)  # index MCP
    kp[17] = (-0.02, 0.03, 0.0)  # pinky MCP: a = +y, so the palmar fallback of a finger is +z
    kp[7] = (0.0, 0.0, 0.0)  # index DIP = j0 of index_distal
    kp[8] = (LENGTH, 0.0, 0.0)  # index TIP = j1
    offsets = np.zeros((num_frames, 3)) if offsets is None else np.asarray(offsets)
    return HumanHandSequence(
        keypoints=kp[None] + offsets[:, None],
        vertices=verts[None] + offsets[:, None],
        faces=faces,
        vertex_normals=np.broadcast_to(normals, (num_frames, *normals.shape)).copy(),
        vertex_region=np.full(verts.shape[0], REGION),
        fps=30.0,
        tip_apex_vertex=np.zeros(5, dtype=np.int64),
    )


FACE_Z = RADIUS * np.cos(np.pi / N_RING)  # height of the facet facing +z


def patch_weights(centre_index: int, half_len: int = 4, half_ring: int = 4) -> np.ndarray:
    """Weights ``[V]`` of a patch symmetric about axial index ``centre_index`` and y = 0."""
    w = np.zeros((N_LEN, N_RING))
    di = np.arange(-half_len, half_len + 1)
    # Ring indices symmetric about +z: phi_k = (k + 0.5) step, so k = -1 and k = 0 straddle it.
    ks = np.arange(-half_ring, half_ring)
    wk = np.exp(-0.5 * ((ks + 0.5) / 2.0) ** 2)
    wi = np.exp(-0.5 * (di / 2.0) ** 2)
    w[np.ix_(centre_index + di, ks % N_RING)] = wi[:, None] * wk[None, :]
    return w.reshape(-1)


def axial_x(index: int) -> float:
    return LENGTH * index / (N_LEN - 1)


def test_chart_axes() -> None:
    hand = tube_hand()
    rot, origin = region_charts(hand)
    np.testing.assert_allclose(rot[0, REGION], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(origin[0, REGION], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("...ji,...jk->...ik", rot, rot)[0, REGION], np.eye(3), atol=1e-12)


def test_symmetric_patch_lands_at_centre_on_surface() -> None:
    hand = tube_hand()
    w = patch_weights(15)[None]
    a = extract_anchors(hand, w)
    j = a.region_index("index_distal")
    assert a.active[0, j] and a.active.sum() == 1
    np.testing.assert_allclose(a.c[0, j], [axial_x(15), 0.0, FACE_Z], atol=1e-9)
    dist, _, _ = point_mesh_distance(a.c[0, j][None], hand.vertices[0], hand.faces)
    assert dist[0] < 1e-9
    np.testing.assert_allclose(a.d[0, j], [0.0, 0.0, 1.0], atol=1e-9)
    assert a.F[0, j] == pytest.approx(w.sum())
    assert a.region_names == list(REGIONS)


def test_off_centre_patch_snaps_onto_patch_side() -> None:
    """A patch on the +y flank is snapped onto the +y side, not the opposite face."""
    hand = tube_hand()
    w = np.zeros((N_LEN, N_RING))
    w[10:15, 10:14] = 1.0  # ring indices 10..13 are around phi = 90 deg (+y)
    a = extract_anchors(hand, w.reshape(1, -1))
    c = a.c[0, REGION]
    assert c[1] > 0.9 * RADIUS and abs(c[2]) < 0.2 * RADIUS
    assert a.d[0, REGION] @ np.array([0.0, 1.0, 0.0]) > 0.99
    dist, _, _ = point_mesh_distance(c[None], hand.vertices[0], hand.faces)
    assert dist[0] < 1e-9


def test_no_contact_gives_inactive_zero_anchor() -> None:
    hand = tube_hand(3)
    a = extract_anchors(hand, np.zeros((3, hand.num_vertices)))
    assert not a.active.any()
    assert np.all(a.c == 0) and np.all(a.d == 0) and np.all(a.F == 0)


def test_smoothing_keeps_stationary_contact() -> None:
    t_count = 30
    hand = tube_hand(t_count)
    w = np.zeros((t_count, hand.num_vertices))
    w[5:25] = patch_weights(12)
    a = extract_anchors(hand, w, smooth_window=11)
    act = a.active[:, REGION]
    assert act.sum() == 20 and act[5:25].all()
    np.testing.assert_allclose(a.c[act, REGION], np.tile([axial_x(12), 0.0, FACE_Z], (20, 1)), atol=1e-9)


def test_smoothing_has_no_lag_on_linear_motion() -> None:
    """The centred window reproduces a linearly moving contact exactly (no lag)."""
    t_count = 22
    hand = tube_hand(t_count)
    w = np.stack([patch_weights(5 + t) for t in range(t_count)])  # 1 mm per frame along +x
    smoothed = extract_anchors(hand, w, smooth_window=11)
    raw = extract_anchors(hand, w, smooth_window=1)
    np.testing.assert_allclose(smoothed.c, raw.c, atol=1e-9)
    np.testing.assert_allclose(smoothed.c[:, REGION, 0], [axial_x(5 + t) for t in range(t_count)], atol=1e-9)


def test_smoothing_reduces_jitter_without_mixing_segments() -> None:
    t_count = 40
    hand = tube_hand(t_count)
    w = np.zeros((t_count, hand.num_vertices))
    jitter = np.where(np.arange(t_count) % 2 == 0, 1, -1)
    for t in range(15):
        w[t] = patch_weights(8 + jitter[t])  # jittering around index 8
    for t in range(20, 40):
        w[t] = patch_weights(20)  # second segment, far away
    smoothed = extract_anchors(hand, w, smooth_window=11)
    raw = extract_anchors(hand, w, smooth_window=1)
    x_s, x_r = smoothed.c[:, REGION, 0], raw.c[:, REGION, 0]
    seg1 = np.arange(15)
    assert np.std(x_s[seg1] - axial_x(8)) < 0.5 * np.std(x_r[seg1] - axial_x(8))
    # Inactive gap frames stay inactive and the far segment does not leak into the first one.
    assert not smoothed.active[15:20, REGION].any()
    assert np.all(np.abs(x_s[seg1] - axial_x(8)) <= 1e-3 + 1e-12)
    np.testing.assert_allclose(x_s[20:], axial_x(20), atol=1e-9)


def test_invalid_inputs() -> None:
    hand = tube_hand(2)
    with pytest.raises(ValueError):
        extract_anchors(hand, np.zeros((3, hand.num_vertices)))
    with pytest.raises(ValueError):
        extract_anchors(hand, -np.ones((2, hand.num_vertices)))
    with pytest.raises(ValueError):
        extract_anchors(hand, np.zeros((2, hand.num_vertices)), smooth_window=4)
    with pytest.raises(ValueError):
        extract_anchors(hand, np.zeros((2, hand.num_vertices)), min_weight=-1.0)
    with pytest.raises(ValueError):  # cleaned activity of the wrong shape
        extract_anchors(hand, np.zeros((2, hand.num_vertices)), active=np.ones((2, 3), bool))
    with pytest.raises(ValueError):  # a cleaned segment without any measured frame
        extract_anchors(hand, np.zeros((2, hand.num_vertices)), active=np.ones((2, len(REGIONS)), bool))


def test_patch_depth_jitter_is_smoothed() -> None:
    """A flank patch whose angular extent jitters: c depends on the smoothed chart point only.

    The patch grows towards the pad by a random amount every frame, which moves its chart
    height z as much as its y. Smoothing (x, y) alone would let the height jitter leak into
    the closest-point snap.
    """
    t_count = 41
    hand = tube_hand(t_count)
    rng = np.random.default_rng(1)
    w = np.zeros((t_count, N_LEN, N_RING))
    for t in range(t_count):
        w[t, 10:20, 8 - rng.integers(1, 7) : 10] = 1.0  # ring index 8 is at 64 deg on the flank
    w = w.reshape(t_count, -1)
    angle = lambda a: np.degrees(np.arctan2(a.c[5:-5, REGION, 1], a.c[5:-5, REGION, 2]))  # noqa: E731
    raw = angle(extract_anchors(hand, w, smooth_window=1))
    smoothed = angle(extract_anchors(hand, w, smooth_window=11))
    assert np.std(smoothed) < 0.3 * np.std(raw)


def test_smoothing_runs_over_cleaned_segments() -> None:
    """One-frame dropouts filled by the clean-up do not split the step (ii) moving average."""
    t_count = 64
    hand = tube_hand(t_count)
    rng = np.random.default_rng(0)
    w = np.stack([patch_weights(15 + rng.integers(-3, 4)) for _ in range(t_count)])
    w[8::8] = 0.0  # a one-frame dropout every 8 frames
    clean = postprocess_activity(region_activity(hand, w), hand.fps, PostprocessConfig())
    assert clean[:, REGION].all()
    cleaned = extract_anchors(hand, w, active=clean)
    assert cleaned.active[:, REGION].all()
    measured = region_activity(hand, w)[:, REGION]
    split = postprocess_anchors(extract_anchors(hand, w), hand, PostprocessConfig())  # smoothed per piece
    err = lambda a: np.std(a.c[:, REGION, 0] - axial_x(15))  # noqa: E731
    assert err(cleaned) < 0.75 * err(split)
    # The dropout frames are filled from their neighbours, on the surface, with the measured force scale.
    gap = ~measured
    assert np.all(cleaned.F[gap, REGION] > 0)
    dist, _, _ = point_mesh_distance(cleaned.c[gap, REGION], hand.vertices[0], hand.faces)
    assert dist.max() < 1e-9


def test_postprocess_fills_gap_on_moving_hand() -> None:
    """Gap-filled frames are interpolated in the pad chart and follow the moving hand."""
    t_count = 20
    offsets = np.zeros((t_count, 3))
    offsets[:, 1] = 0.002 * np.arange(t_count)  # the hand slides along +y
    hand = tube_hand(t_count, offsets)
    w = np.zeros((t_count, hand.num_vertices))
    w[2:9] = patch_weights(10)
    w[11:18] = patch_weights(14)
    a = extract_anchors(hand, w, smooth_window=1)
    out = postprocess_anchors(a, hand, PostprocessConfig(min_on=0.1, min_off=0.1, onset_sync=0.0))
    act = out.active[:, REGION]
    assert act[2:18].all() and not act[:2].any() and not act[18:].any()
    for t, frac in ((9, 1 / 3), (10, 2 / 3)):
        expected = np.array([axial_x(10) + frac * (axial_x(14) - axial_x(10)), offsets[t, 1], FACE_Z])
        np.testing.assert_allclose(out.c[t, REGION], expected, atol=1e-9)
        np.testing.assert_allclose(out.d[t, REGION], [0.0, 0.0, 1.0], atol=1e-9)
        assert out.F[t, REGION] == pytest.approx(a.F[8, REGION])
    # Measured frames are untouched.
    np.testing.assert_allclose(out.c[a.active], a.c[a.active])


def test_contact_anchors_validation_and_round_trip(tmp_path) -> None:
    hand = tube_hand(4)
    w = np.zeros((4, hand.num_vertices))
    w[1:3] = patch_weights(15)
    a = extract_anchors(hand, w)
    for name in ("anchors.npz", "anchors_no_suffix"):
        saved = a.save(tmp_path / name)
        assert saved.suffix == ".npz" and saved.exists()
        b = ContactAnchors.load(tmp_path / name)
        assert b.region_names == a.region_names and b.fps == a.fps and b.meta == a.meta
        for key in ("c", "d", "F", "active"):
            np.testing.assert_array_equal(getattr(b, key), getattr(a, key))
    with pytest.raises(ValueError):
        ContactAnchors(["palm"], np.zeros((2, 1, 3)), np.zeros((2, 1, 3)), -np.ones((2, 1)), np.ones((2, 1)))
    with pytest.raises(ValueError):
        ContactAnchors(["nope"], np.zeros((2, 1, 3)), np.zeros((2, 1, 3)), np.zeros((2, 1)), np.ones((2, 1)))
    with pytest.raises(ValueError):  # an active anchor needs a push direction
        ContactAnchors(["palm"], np.ones((1, 1, 3)), np.zeros((1, 1, 3)), np.ones((1, 1)), [[True]])
    # Inactive entries are zeroed.
    c = ContactAnchors(["palm"], np.ones((2, 1, 3)), np.ones((2, 1, 3)), np.ones((2, 1)), [[True], [False]])
    assert np.all(c.c[1] == 0) and c.F[1, 0] == 0
    np.testing.assert_allclose(np.linalg.norm(c.d[0, 0]), 1.0)
