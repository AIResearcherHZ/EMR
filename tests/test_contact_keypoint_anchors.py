"""contact.keypoint_anchors: anchors from hand keypoints and the object mesh."""

from __future__ import annotations

import numpy as np
import trimesh

from extreme_motion_retargeting.contact.keypoint_anchors import anchors_from_keypoints
from extreme_motion_retargeting.human.regions import REGIONS


def _hand(index_tip_z: float) -> np.ndarray:
    """21 keypoints far above a box except the index finger, whose tip is at ``index_tip_z``."""
    kp = np.zeros((21, 3))
    kp[:, 2] = 0.3
    kp[:, 0] = np.linspace(-0.05, 0.05, 21)
    kp[5:9] = [[0.0, 0.0, 0.10], [0.0, 0.0, 0.07], [0.0, 0.0, 0.04], [0.0, 0.0, index_tip_z]]
    return kp


def test_touching_segment_gets_an_anchor_on_the_surface():
    box = trimesh.creation.box(extents=(0.2, 0.2, 0.04))  # top face at z = 0.02
    poses = np.repeat(np.eye(4)[None], 5, 0)
    kp = np.stack([_hand(0.025)] * 5)  # index tip 5 mm above the top face
    A = anchors_from_keypoints(kp, box, poses, fps=30.0, reach=0.012, palm_reach=0.0, surface_samples=200000)
    r = REGIONS.index("index_distal")
    assert A.active[:, r].all()
    assert A.active.sum() == 5  # only that segment, on every frame
    np.testing.assert_allclose(A.c[:, r, 2], 0.02, atol=1e-9)
    np.testing.assert_allclose(A.c[:, r, :2], 0.0, atol=3e-3)
    np.testing.assert_allclose(A.d[:, r], [[0.0, 0.0, -1.0]] * 5, atol=1e-9)  # pushing into the box
    assert np.all((A.F[:, r] > 0.1) & (A.F[:, r] <= 1.0))


def test_one_frame_flicker_is_removed():
    box = trimesh.creation.box(extents=(0.2, 0.2, 0.04))
    poses = np.repeat(np.eye(4)[None], 5, 0)
    kp = np.stack([_hand(0.06)] * 5)
    kp[2] = _hand(0.025)  # touches on one frame only
    A = anchors_from_keypoints(kp, box, poses, palm_reach=0.0)
    assert not A.active.any()
