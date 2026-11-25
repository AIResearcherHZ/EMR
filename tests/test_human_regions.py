"""Tests for extreme_motion_retargeting.human.regions (region vocabulary and keypoint tables)."""

from __future__ import annotations

import pytest

from extreme_motion_retargeting.human import regions as R


def test_region_vocabulary() -> None:
    assert len(R.REGIONS) == 18 == R.NUM_REGIONS
    assert len(R.FINGER_REGIONS) == 15
    assert R.REGIONS[15:] == ("palm", "upper_palm", "pinky_base")
    assert len(set(R.REGIONS)) == 18
    for i, name in enumerate(R.REGIONS):
        assert R.REGION_INDEX[name] == i == R.region_index(name) == R.region_index(i)
    for k, finger in enumerate(R.FINGERS):
        for s, segment in enumerate(R.SEGMENTS):
            name = R.finger_region(finger, segment)
            assert name == f"{finger}_{segment}" == R.REGIONS[3 * k + s]
            assert R.region_finger(name) == finger and R.region_segment(name) == segment
            assert R.is_finger_region(name)
        assert R.distal_region(finger) == f"{finger}_distal"
    for name in R.PALM_REGIONS:
        assert R.region_finger(name) is None and not R.is_finger_region(name)


def test_keypoint_tables() -> None:
    assert len(R.KEYPOINT_NAMES) == R.NUM_KEYPOINTS == 21
    assert R.KEYPOINT_NAMES[0] == "wrist"
    assert R.FINGER_KEYPOINTS["thumb"] == (1, 2, 3, 4)
    assert R.FINGER_KEYPOINTS["index"] == (5, 6, 7, 8)
    assert R.FINGER_KEYPOINTS["pinky"] == (17, 18, 19, 20)
    assert R.TIP_KEYPOINTS == (4, 8, 12, 16, 20)
    assert R.KEYPOINT_NAMES[1] == "thumb_cmc" and R.KEYPOINT_NAMES[7] == "index_dip"
    assert len(R.BONES) == 20
    assert R.BONES[0] == (0, 1) and R.BONES[3] == (3, 4) and R.BONES[4] == (0, 5)


def test_bounding_keypoints_are_valid() -> None:
    for name in R.REGIONS:
        j0, j1 = R.region_bounding_keypoints(name)
        assert 0 <= j0 < 21 and 0 <= j1 < 21 and j0 != j1
    for finger in R.FINGERS:
        kp = R.FINGER_KEYPOINTS[finger]
        assert R.region_bounding_keypoints(f"{finger}_proximal") == (kp[0], kp[1])
        assert R.region_bounding_keypoints(f"{finger}_middle") == (kp[1], kp[2])
        assert R.region_bounding_keypoints(f"{finger}_distal") == (kp[2], kp[3])
    # Eq. 2 examples: DIP -> TIP for the distal region; thumb distal = IP -> TIP.
    assert R.region_bounding_keypoints("index_distal") == (7, 8)
    assert R.region_bounding_keypoints("thumb_proximal") == (1, 2)
    assert R.region_bounding_keypoints("thumb_distal") == (3, 4)
    assert R.region_bounding_keypoints("palm") == (0, 9)
    assert R.region_bounding_keypoints("pinky_base") == (0, 17)


def test_lookup_errors() -> None:
    with pytest.raises(KeyError):
        R.region_index("wrist")
    with pytest.raises(IndexError):
        R.region_index(18)
    with pytest.raises(KeyError):
        R.finger_index("toe")
