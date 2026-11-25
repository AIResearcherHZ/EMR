"""HUMOTO: the glTF reader, the clip ids and (when the data is there) one converted clip as HOI input."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.datasets import hoi_clips

SEQ = "drinking_from_mug_with_right_hand-815"


def test_clip_ids() -> None:
    e = hoi_clips.parse_clip_id(f"humoto:{SEQ}@10-70")
    assert (e.dataset, e.sequence, e.window) == ("humoto", SEQ, (10, 70))
    assert e.name == f"humoto_{SEQ}"
    assert hoi_clips.parse_clip_id(e.name).sequence == SEQ
    assert hoi_clips.parse_clip_id("humoto:a-1/mug").name == "humoto_a-1_mug"
    assert [c.dataset for c in hoi_clips.read_clip_entries("hoi_humoto5")] == ["humoto"] * 5


def test_trs_and_kabsch() -> None:
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.datasets.gltf import trs_matrix
    from extreme_motion_retargeting.datasets.humoto import kabsch, min_rotation

    q = Rotation.from_rotvec([0.1, -0.4, 0.3])
    M = trs_matrix(np.array([1.0, 2.0, 3.0]), q.as_quat(), np.array([2.0, 2.0, 2.0]))
    assert np.allclose(M[:3, :3], 2.0 * q.as_matrix()) and np.allclose(M[:3, 3], [1, 2, 3])
    a = np.random.default_rng(0).normal(size=(6, 3))
    assert np.allclose(kabsch(a, a @ q.as_matrix().T), q.as_matrix())
    R = min_rotation(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])


def _raw_or_skip():
    from extreme_motion_retargeting.datasets import humoto

    try:
        humoto.glb_path(SEQ)
    except FileNotFoundError:
        pytest.skip("HUMOTO data not available")
    return humoto


def test_read_glb() -> None:
    humoto = _raw_or_skip()
    clip = humoto.read_humoto(SEQ)
    assert len(clip.joint_names) == 65 and "RightHandIndex4" in clip.joint_names
    assert [o["name"] for o in clip.objects] == ["mug"]
    assert np.allclose(np.diff(clip.times), 1 / 30)
    # The floor is y = 0, the character stands on it; the mug is held at hand height.
    toes = clip.positions()[:, clip.index("LeftToeBase"), 1]
    assert np.all(np.abs(toes) < 0.03)
    hand = clip.positions()[:, clip.index("RightHand")]
    assert np.median(np.linalg.norm(hand - clip.objects[0]["poses"][:, :3, 3], axis=1)) < 0.2


def test_load_converted_clip() -> None:
    _raw_or_skip()
    from extreme_motion_retargeting.datasets.humoto_hoi import converted_path

    try:
        converted_path(SEQ)
    except FileNotFoundError:
        pytest.skip("HUMOTO clip not converted (scripts/data/hoi/humoto_to_smplx.py)")
    clip = hoi_clips.load_hoi_clip(f"humoto:{SEQ}@0-20", anchor_cache=False)
    assert clip.human_model == "smplx" and clip.num_frames == 20 and clip.fps == 30.0
    assert clip.meta["object"] == "mug" and clip.meta["dataset"] == "humoto"
    b = clip.body
    w = b.positions[:, b.indices(["right_wrist"])[0]]
    assert np.abs(w - clip.hands["right"].keypoints[:, 0]).max() < 1e-3  # SMPL-X wrist on the MANO wrist
    assert clip.contact_frames["right"].any() and not clip.contact_frames["left"].any()
    assert clip.hands["left"].side == "left"
