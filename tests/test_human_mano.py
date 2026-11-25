"""Tests for extreme_motion_retargeting.human.mano.

The real-model test runs only when ``$EMR_MANO_DIR`` points to a directory holding
``MANO_RIGHT.pkl``. The adapter logic is also tested against a MANO-like stand-in built from
the synthetic hand (same 16-part structure, MANO joint order).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
import trimesh

from extreme_motion_retargeting.human.mano import (
    KEYPOINT_FROM_MANO,
    MANO_DIR_ENV,
    MANO_FINGER_ORDER,
    MANO_PART_REGION,
    ManoAdapter,
    resolve_mano_path,
)
from extreme_motion_retargeting.geometry.mesh import points_inside_mesh
from extreme_motion_retargeting.human.regions import FINGERS, NUM_REGIONS, REGION_INDEX, TIP_KEYPOINTS, distal_region
from extreme_motion_retargeting.human.synthetic import build_hand


def _mano_available() -> bool:
    try:
        resolve_mano_path()
    except FileNotFoundError:
        return False
    return True


def test_tables() -> None:
    assert sorted(KEYPOINT_FROM_MANO.tolist()) == list(range(21))
    assert sorted(MANO_PART_REGION[1:].tolist()) == list(range(15))
    assert MANO_PART_REGION[0] == -1
    # MANO order: index, middle, pinky, ring, thumb.
    assert MANO_PART_REGION[1] == REGION_INDEX["index_proximal"]
    assert MANO_PART_REGION[9] == REGION_INDEX["pinky_distal"]
    assert MANO_PART_REGION[10] == REGION_INDEX["ring_proximal"]
    assert MANO_PART_REGION[13] == REGION_INDEX["thumb_proximal"]
    assert KEYPOINT_FROM_MANO[1] == 13 and KEYPOINT_FROM_MANO[17] == 7 and KEYPOINT_FROM_MANO[4] == 16


def test_missing_model_raises(tmp_path, monkeypatch) -> None:
    import extreme_motion_retargeting.paths as paths

    monkeypatch.delenv(MANO_DIR_ENV, raising=False)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "no_data")  # the default <data>/body_models is missing
    with pytest.raises(FileNotFoundError, match=MANO_DIR_ENV):
        resolve_mano_path()
    with pytest.raises(FileNotFoundError):
        resolve_mano_path(tmp_path)
    with pytest.raises(FileNotFoundError):
        ManoAdapter(tmp_path / "missing")


class FakeMano:
    """MANO-like stand-in from the synthetic hand: rigid global pose only (hand_pose = 0)."""

    def __init__(self) -> None:
        hand = build_hand()
        self.hand = hand
        self.faces = hand.faces
        self.v_template = hand.rest_vertices
        # Our bone 1 + 3k + s -> MANO part base(finger) + s.
        perm = np.zeros(16, dtype=np.int64)
        for k, finger in enumerate(FINGERS):
            base = 1 + 3 * MANO_FINGER_ORDER.index(finger)
            perm[base : base + 3] = 1 + 3 * k + np.arange(3)
        self.lbs_weights = torch.as_tensor(hand.skin_weights[:, perm])
        rest_bones = hand.bone_transforms(np.zeros((5, 4)))
        self.joints = rest_bones[perm, :3, 3]
        self.pose_mean = torch.zeros(48)
        self.num_betas = 10
        _, kp = hand.pose(np.zeros((5, 4)))
        dist = np.linalg.norm(hand.rest_vertices[:, None] - kp[list(TIP_KEYPOINTS)], axis=-1)
        self.tip_vertex_ids = tuple(np.argmin(dist, axis=0).tolist())

    def __call__(self, betas, global_orient, hand_pose, transl) -> SimpleNamespace:
        assert torch.allclose(hand_pose, torch.zeros_like(hand_pose))
        rot = Rotation.from_rotvec(global_orient.double().numpy()).as_matrix()
        tr = transl.double().numpy()[:, None]
        return SimpleNamespace(
            vertices=torch.as_tensor(self.v_template @ np.swapaxes(rot, 1, 2) + tr),
            joints=torch.as_tensor(self.joints @ np.swapaxes(rot, 1, 2) + tr),
        )


@pytest.fixture(scope="module")
def fake() -> FakeMano:
    return FakeMano()


def test_adapter_with_mano_like_model(fake: FakeMano) -> None:
    adapter = ManoAdapter(model=fake, tip_vertex_ids=fake.tip_vertex_ids)
    rng = np.random.default_rng(0)
    go = rng.normal(scale=0.8, size=(3, 3))
    transl = rng.normal(scale=0.1, size=(3, 3))
    seq = adapter.sequence(go, np.zeros((3, 45)), transl=transl, fps=25.0)
    hand = fake.hand
    # Finger labels from argmax skinning match the synthetic hand's labels.
    np.testing.assert_array_equal(seq.vertex_region, hand.vertex_region)
    np.testing.assert_array_equal(seq.tip_apex_vertex, hand.tip_apex_vertex)
    # Keypoints in our 21-point order.
    _, kp_rest = hand.pose(np.zeros((5, 4)))
    rot = Rotation.from_rotvec(go).as_matrix()
    expected = kp_rest @ np.swapaxes(rot, 1, 2) + transl[:, None]
    np.testing.assert_allclose(seq.keypoints, expected, atol=1e-5)
    r, _ = seq.palm_frame(1)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
    assert seq.fps == 25.0 and seq.meta["source"] == "mano"


@pytest.mark.skipif(not _mano_available(), reason=f"set ${MANO_DIR_ENV} to a directory with MANO_RIGHT.pkl")
def test_real_mano_model() -> None:
    adapter = ManoAdapter(resolve_mano_path())
    rng = np.random.default_rng(0)
    t = 4
    seq = adapter.sequence(
        rng.normal(scale=0.5, size=(t, 3)), rng.normal(scale=0.2, size=(t, 45)), betas=np.zeros(10)
    )
    assert seq.vertices.shape == (t, 778, 3) and seq.keypoints.shape == (t, 21, 3)
    counts = np.bincount(seq.vertex_region, minlength=NUM_REGIONS)
    assert np.all(counts > 0)
    for k, finger in enumerate(FINGERS):
        assert seq.vertex_region[seq.tip_apex_vertex[k]] == REGION_INDEX[distal_region(finger)]
        # TIP keypoints are the fingertip vertices.
        tip = seq.vertices[:, adapter.tip_vertex_ids[k]]
        np.testing.assert_allclose(seq.keypoints[:, TIP_KEYPOINTS[k]], tip)
    # Outward normals: a 1 mm step along the normal leaves the mesh, a step against it enters.
    # (A centroid-based test is not used: curled poses pull the centroid toward the fingers.)
    palm = np.isin(seq.vertex_region, [15, 16, 17])
    v, n = seq.vertices[0], seq.vertex_normals[0]
    mesh = trimesh.Trimesh(v, adapter.faces, process=False)
    assert mesh.volume > 0
    outside = ~points_inside_mesh(v + 1e-3 * n, mesh)
    inside = points_inside_mesh(v - 1e-3 * n, mesh)
    # Random poses can curl fingers into each other, so an outward step may enter another finger.
    assert outside.mean() > 0.9 and outside[palm].mean() > 0.95 and inside.mean() > 0.98
    w, _ = seq.palm_frames()
    np.testing.assert_allclose(np.linalg.det(w), 1.0, atol=1e-6)


class _DeviceRecordingModel:
    """MANO-like model on the ``meta`` device that records the device of every input."""

    def __init__(self, fake: FakeMano) -> None:
        self.faces, self.lbs_weights, self.pose_mean = fake.faces, fake.lbs_weights, fake.pose_mean
        self.num_betas = fake.num_betas
        self.shapedirs = torch.zeros(1, dtype=torch.float32, device="meta")
        self.fake = fake
        self.seen: dict[str, tuple[torch.device, torch.dtype]] = {}

    def __call__(self, **inputs: torch.Tensor) -> SimpleNamespace:
        self.seen = {k: (v.device, v.dtype) for k, v in inputs.items()}
        t = inputs["global_orient"].shape[0]
        zeros = {k: torch.zeros(v.shape, dtype=torch.float64) for k, v in inputs.items()}
        out = self.fake(**zeros)
        return SimpleNamespace(vertices=out.vertices.expand(t, -1, -1), joints=out.joints.expand(t, -1, -1))


def test_forward_inputs_follow_model_device(fake: FakeMano) -> None:
    # Regression: inputs used to be built on the CPU whatever the model's device.
    model = _DeviceRecordingModel(fake)
    adapter = ManoAdapter(model=model, tip_vertex_ids=fake.tip_vertex_ids)
    verts, kp = adapter.forward(np.zeros((2, 3)), np.zeros((2, 45)))
    assert set(model.seen) == {"betas", "global_orient", "hand_pose", "transl"}
    assert all(dev.type == "meta" and dt == torch.float32 for dev, dt in model.seen.values())
    assert verts.shape == (2, fake.hand.num_vertices, 3) and kp.shape == (2, 21, 3)
