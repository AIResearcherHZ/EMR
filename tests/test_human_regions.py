"""Tests for emr.human.regions (region vocabulary and keypoint tables)."""

from __future__ import annotations

import pytest

from emr.human import regions


def test_region_vocabulary() -> None:
    assert len(regions.REGIONS) == 18 == regions.NUM_REGIONS
    assert len(regions.FINGER_REGIONS) == 15
    assert regions.REGIONS[15:] == ("palm", "upper_palm", "pinky_base")
    assert len(set(regions.REGIONS)) == 18
    for i, name in enumerate(regions.REGIONS):
        assert regions.REGION_INDEX[name] == i == regions.region_index(name) == regions.region_index(i)
    for k, finger in enumerate(regions.FINGERS):
        for s, segment in enumerate(regions.SEGMENTS):
            name = regions.finger_region(finger, segment)
            assert name == f"{finger}_{segment}" == regions.REGIONS[3 * k + s]
            assert regions.region_finger(name) == finger and regions.region_segment(name) == segment
            assert regions.is_finger_region(name)
        assert regions.distal_region(finger) == f"{finger}_distal"
    for name in regions.PALM_REGIONS:
        assert regions.region_finger(name) is None and not regions.is_finger_region(name)


def test_keypoint_tables() -> None:
    assert len(regions.KEYPOINT_NAMES) == regions.NUM_KEYPOINTS == 21
    assert regions.KEYPOINT_NAMES[0] == "wrist"
    assert regions.FINGER_KEYPOINTS["thumb"] == (1, 2, 3, 4)
    assert regions.FINGER_KEYPOINTS["index"] == (5, 6, 7, 8)
    assert regions.FINGER_KEYPOINTS["pinky"] == (17, 18, 19, 20)
    assert regions.TIP_KEYPOINTS == (4, 8, 12, 16, 20)
    assert regions.KEYPOINT_NAMES[1] == "thumb_cmc" and regions.KEYPOINT_NAMES[7] == "index_dip"
    assert len(regions.BONES) == 20
    assert regions.BONES[0] == (0, 1) and regions.BONES[3] == (3, 4) and regions.BONES[4] == (0, 5)


def test_bounding_keypoints_are_valid() -> None:
    for name in regions.REGIONS:
        j0, j1 = regions.region_bounding_keypoints(name)
        assert 0 <= j0 < 21 and 0 <= j1 < 21 and j0 != j1
    for finger in regions.FINGERS:
        kp = regions.FINGER_KEYPOINTS[finger]
        assert regions.region_bounding_keypoints(f"{finger}_proximal") == (kp[0], kp[1])
        assert regions.region_bounding_keypoints(f"{finger}_middle") == (kp[1], kp[2])
        assert regions.region_bounding_keypoints(f"{finger}_distal") == (kp[2], kp[3])
    # Eq. 2 examples: DIP -> TIP for the distal region; thumb distal = IP -> TIP.
    assert regions.region_bounding_keypoints("index_distal") == (7, 8)
    assert regions.region_bounding_keypoints("thumb_proximal") == (1, 2)
    assert regions.region_bounding_keypoints("thumb_distal") == (3, 4)
    assert regions.region_bounding_keypoints("palm") == (0, 9)
    assert regions.region_bounding_keypoints("pinky_base") == (0, 17)


def test_lookup_errors() -> None:
    with pytest.raises(KeyError):
        regions.region_index("wrist")
    with pytest.raises(IndexError):
        regions.region_index(18)
    with pytest.raises(KeyError):
        regions.finger_index("toe")
