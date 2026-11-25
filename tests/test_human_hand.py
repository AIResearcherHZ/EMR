"""Tests for extreme_motion_retargeting.human.hand (HumanHandSequence and palmar geometry helpers)."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from extreme_motion_retargeting.human.hand import (
    APEX_DISTAL_FRACTION,
    APEX_PLATEAU_TOL,
    PAD_NORMAL_RADIUS,
    HumanHandSequence,
    bone_directions_from_keypoints,
    compute_vertex_normals,
    fallback_palmar_directions,
    label_palm_points,
    pad_apex_index,
    palm_frames_from_keypoints,
)
from extreme_motion_retargeting.human.regions import (
    FINGERS,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    REGION_BOUNDS,
    REGION_INDEX,
    REGIONS,
    WRIST,
    distal_region,
)
from extreme_motion_retargeting.human.synthetic import HandShape, build_hand, make_episode


@pytest.fixture(scope="module")
def rest_sequence() -> HumanHandSequence:
    hand = build_hand()
    theta = np.zeros((2, 5, 4))
    theta[1, 1:, 0] = 0.6  # flex the four MCPs in frame 1
    return hand.sequence(theta, np.repeat(np.eye(4)[None], 2, axis=0))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_palm_frame_orthonormal_right_handed() -> None:
    rng = np.random.default_rng(0)
    kp = rng.standard_normal((50, 21, 3))
    w = palm_frames_from_keypoints(kp)
    np.testing.assert_allclose(w @ np.swapaxes(w, -1, -2), np.broadcast_to(np.eye(3), w.shape), atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(w), 1.0, atol=1e-10)
    # Eq. 7: f points from the wrist to the middle knuckle, a lies in span(f, index->pinky).
    f = kp[:, MIDDLE_MCP] - kp[:, WRIST]
    np.testing.assert_allclose(w[:, :, 0], f / np.linalg.norm(f, axis=-1, keepdims=True), atol=1e-10)
    a = kp[:, PINKY_MCP] - kp[:, INDEX_MCP]
    assert np.all(np.sum(w[:, :, 1] * a, axis=-1) > 0)
    np.testing.assert_allclose(np.einsum("ti,ti->t", np.cross(w[:, :, 0], a), w[:, :, 1]), 0.0, atol=1e-10)


def test_palm_frame_on_hand(rest_sequence: HumanHandSequence) -> None:
    r, origin = rest_sequence.palm_frame(0)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
    assert np.linalg.det(r) == pytest.approx(1.0)
    np.testing.assert_allclose(origin, rest_sequence.keypoints[0, WRIST])
    # Synthetic hand frame: palm faces -z, so f x a is the palmar normal (0, 0, -1).
    np.testing.assert_allclose(rest_sequence.palmar_normal(0), [0.0, 0.0, -1.0], atol=0.05)
    rs, origins = rest_sequence.palm_frames()
    assert rs.shape == (2, 3, 3) and origins.shape == (2, 3)


def test_palm_frame_equivariance(rest_sequence: HumanHandSequence) -> None:
    rot = _random_rotation(np.random.default_rng(1))
    kp = rest_sequence.keypoints[0] @ rot.T + np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(palm_frames_from_keypoints(kp), rot @ rest_sequence.palm_frame(0)[0], atol=1e-10)


def test_bone_directions(rest_sequence: HumanHandSequence) -> None:
    d = rest_sequence.bone_directions(0)
    assert d.shape == (20, 3)
    np.testing.assert_allclose(np.linalg.norm(d, axis=-1), 1.0)
    assert rest_sequence.bone_directions().shape == (2, 20, 3)
    batched = bone_directions_from_keypoints(rest_sequence.keypoints)
    np.testing.assert_allclose(batched[1], rest_sequence.bone_directions(1))


def test_vertex_normals_outward_on_sphere() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2)
    n = compute_vertex_normals(np.asarray(mesh.vertices)[None], mesh.faces)[0]
    radial = mesh.vertices / np.linalg.norm(mesh.vertices, axis=1, keepdims=True)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.all(np.sum(n * radial, axis=1) > 0.995)


def test_palmar_directions(rest_sequence: HumanHandSequence) -> None:
    dirs = rest_sequence.palmar_directions(0)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-9)
    axes = rest_sequence.region_axes(0)
    np.testing.assert_allclose(np.sum(dirs[:15] * axes[:15], axis=-1), 0.0, atol=1e-9)
    # Flat fingers: the palmar direction of every finger region points to the palm side.
    for finger in FINGERS[1:]:
        for seg in ("proximal", "middle", "distal"):
            assert dirs[REGION_INDEX[f"{finger}_{seg}"]] @ np.array([0.0, 0.0, -1.0]) > 0.95
    # The keypoint-only fallback agrees with the mesh-based direction on flat fingers.
    fb = fallback_palmar_directions(rest_sequence.keypoints[0])
    for r in range(3, 15):
        assert fb[r] @ dirs[r] > 0.95
    # Flexed MCP (frame 1): the proximal palmar direction rotates with the bone.
    d1 = rest_sequence.palmar_direction(1, "index_proximal")
    e1 = rest_sequence.region_axes(1)[REGION_INDEX["index_proximal"]]
    assert abs(d1 @ e1) < 1e-9 and d1[2] < -0.7
    chart, origin = rest_sequence.region_frame(1, "index_proximal")
    np.testing.assert_allclose(chart.T @ chart, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(chart[:, 2], d1, atol=1e-9)


def test_apex_in_distal_region(rest_sequence: HumanHandSequence) -> None:
    kp = rest_sequence.keypoints[0]
    v0 = rest_sequence.vertices[0]
    for k, finger in enumerate(FINGERS):
        v = rest_sequence.tip_apex_vertex[k]
        r = REGION_INDEX[distal_region(finger)]
        assert rest_sequence.vertex_region[v] == r
        assert rest_sequence.vertex_palmar[v]
        # Robot rule: palmar samples in the distal 2/3 of the pad's axial extent; the apex
        # lies on the 1 mm protrusion plateau.
        p = rest_sequence.palmar_direction(0, r)
        axis = rest_sequence.region_axes(0)[r]
        ids = rest_sequence.region_vertices(r)
        t = v0[ids] @ axis
        window = t >= t.max() - APEX_DISTAL_FRACTION * (t.max() - t.min())
        cand = ids[window & rest_sequence.vertex_palmar[ids]]
        assert v in cand
        assert v0[v] @ p >= np.max(v0[cand] @ p) - APEX_PLATEAU_TOL
    apex = rest_sequence.vertices[0, rest_sequence.tip_apex_vertex]
    np.testing.assert_allclose(rest_sequence.palmar_apex(0), apex)


def test_pad_apex_index_plateau_centroid() -> None:
    # A flat pad with a 0.5 mm wide ridge: the plateau is the ridge, its centroid the middle.
    t = np.linspace(0.0, 0.02, 21)
    height = np.where(np.abs(t - 0.012) <= 0.0025, 0.0095, 0.008)
    pts = np.stack([t, np.zeros_like(t), -height], axis=1)
    i = pad_apex_index(pts, np.array([1.0, 0, 0]), np.array([0, 0, -1.0]))
    assert abs(t[i] - 0.012) < 1e-9
    # Candidates outside the distal 2/3 or off the palmar mask are ignored.
    mask = np.ones(t.size, dtype=bool)
    mask[np.abs(t - 0.012) <= 0.0025] = False
    j = pad_apex_index(pts, np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), mask)
    assert mask[j] and t[j] >= 0.02 - APEX_DISTAL_FRACTION * 0.02


@pytest.mark.parametrize("seed", range(8))
def test_apex_stable_across_hands(seed: int) -> None:
    # The pulp bulge peaks mid-segment, so the apex sits at u ~ 1/2 along DIP -> TIP on every
    # finger and every random hand, well inside the search window (regression: it used to
    # jump by one ring at the window boundary).
    hand = build_hand(HandShape().scaled(np.random.default_rng(seed)))
    _, kp = hand.pose(np.zeros((5, 4)))
    for k, finger in enumerate(FINGERS):
        j0, j1 = REGION_BOUNDS[REGION_INDEX[distal_region(finger)]]
        axis = kp[j1] - kp[j0]
        u = (hand.rest_vertices[hand.tip_apex_vertex[k]] - kp[j0]) @ axis / (axis @ axis)
        assert 0.45 < u < 0.55, (finger, u)


def test_pad_normal(rest_sequence: HumanHandSequence) -> None:
    normals = rest_sequence.pad_normals()
    assert normals.shape == (2, 5, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0)
    for k, finger in enumerate(FINGERS):
        n = rest_sequence.pad_normal(0, finger)
        np.testing.assert_allclose(n, normals[0, k])
        assert n @ rest_sequence.palmar_direction(0, distal_region(finger)) > np.cos(np.deg2rad(30))
    # The averaging neighbourhood: palmar distal vertices within the radius of the apex.
    w = rest_sequence._pad_weights
    v0 = rest_sequence.vertices[0]
    for k, finger in enumerate(FINGERS):
        ids = np.nonzero(w[k])[0]
        assert np.all(rest_sequence.vertex_palmar[ids])
        assert np.all(rest_sequence.vertex_region[ids] == REGION_INDEX[distal_region(finger)])
        d = np.linalg.norm(v0[ids] - v0[rest_sequence.tip_apex_vertex[k]], axis=1)
        assert np.all(d <= PAD_NORMAL_RADIUS)


def test_label_palm_points(rest_sequence: HumanHandSequence) -> None:
    kp = rest_sequence.keypoints[0]
    w, o = palm_frames_from_keypoints(kp), kp[WRIST]

    def to_world(x: float, y: float) -> np.ndarray:
        return o + w @ np.array([x, y, 0.0])

    x_mcp = (kp[MIDDLE_MCP] - o) @ w[:, 0]
    y_pinky = (kp[PINKY_MCP] - o) @ w[:, 1]
    pts = np.stack([
        to_world(0.3 * x_mcp, 0.0),
        to_world(0.95 * x_mcp, 0.0),
        to_world(0.3 * x_mcp, y_pinky),
        # pinky_base runs along the whole pinky metacarpal, up to the knuckle (App. D).
        to_world(0.95 * x_mcp, y_pinky),
    ])
    labels = label_palm_points(pts, kp)
    assert [REGIONS[i] for i in labels] == ["palm", "upper_palm", "pinky_base", "pinky_base"]


def test_region_frame_origin_is_a_copy(rest_sequence: HumanHandSequence) -> None:
    before = rest_sequence.keypoints.copy()
    _, origin = rest_sequence.region_frame(0, "index_middle")
    origin += 1.0
    np.testing.assert_array_equal(rest_sequence.keypoints, before)


def test_validation_errors(rest_sequence: HumanHandSequence) -> None:
    s = rest_sequence
    args = dict(
        keypoints=s.keypoints, vertices=s.vertices, faces=s.faces, vertex_normals=s.vertex_normals,
        vertex_region=s.vertex_region, fps=30.0, tip_apex_vertex=s.tip_apex_vertex,
    )
    for bad in ({"keypoints": s.keypoints[:1]}, {"vertex_region": s.vertex_region + 18}, {"side": "up"}):
        with pytest.raises(ValueError):
            HumanHandSequence(**{**args, **bad})


def test_save_load_roundtrip(tmp_path, rest_sequence: HumanHandSequence) -> None:
    path = tmp_path / "hand.npz"
    rest_sequence.save(path)
    loaded = HumanHandSequence.load(path)
    keys = ("keypoints", "vertices", "faces", "vertex_normals", "vertex_region", "tip_apex_vertex")
    for key in (*keys, "vertex_palmar"):
        np.testing.assert_array_equal(getattr(loaded, key), getattr(rest_sequence, key))
    assert loaded.fps == rest_sequence.fps and loaded.side == "right"


def test_episode_palm_frames_orthonormal() -> None:
    ep = make_episode("power_cylinder", seed=3)
    w, _ = ep.hand.palm_frames()
    np.testing.assert_allclose(w @ np.swapaxes(w, -1, -2), np.broadcast_to(np.eye(3), w.shape), atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(w), 1.0, atol=1e-10)
