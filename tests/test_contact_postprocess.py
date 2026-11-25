"""Contact clean-up: blink removal, onset synchronization, pre-roll (App. A)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from extreme_motion_retargeting.contact._segments import fill_runs, run_bounds, runs, segment_moving_average
from extreme_motion_retargeting.contact.postprocess import (
    PostprocessConfig,
    apply_pre_roll,
    postprocess_activity,
    remove_blinks,
    synchronize_onsets,
)


def mask(*cols: str) -> np.ndarray:
    """Columns written as strings of '0' / '1' over time."""
    return np.array([[ch == "1" for ch in col] for col in cols]).T


def as_str(m: np.ndarray) -> list[str]:
    return ["".join("1" if v else "0" for v in m[:, r]) for r in range(m.shape[1])]


def test_runs_helpers() -> None:
    s, e = runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool))
    np.testing.assert_array_equal(s, [1, 4, 7])
    np.testing.assert_array_equal(e, [3, 5, 8])
    start, end = run_bounds(np.array([0, 1, 1, 0, 1], dtype=bool))
    np.testing.assert_array_equal(start, [-1, 1, 1, -1, 4])
    np.testing.assert_array_equal(end, [-1, 3, 3, -1, 5])


def test_segment_moving_average_symmetric_shrink() -> None:
    v = np.arange(10, dtype=float)[:, None] ** 2
    act = np.ones(10, dtype=bool)
    out = segment_moving_average(v, act, 5)
    assert out[0, 0] == 0.0  # half-width 0 at the segment edge
    assert out[1, 0] == (0 + 1 + 4) / 3  # half-width 1
    assert out[5, 0] == (9 + 16 + 25 + 36 + 49) / 5


def test_remove_blinks() -> None:
    active = mask(
        "0111101111000",  # 1-frame dropout inside a contact -> filled
        "0001000000000",  # 1-frame spurious touch -> removed
        "0110000111110",  # 2-frame run is short, 5-frame run kept, 4-frame gap kept
        "1100000000011",  # runs touching the clip ends are not special for removal
    )
    out = remove_blinks(active, min_on=3, min_off=3)
    assert as_str(out) == [
        "0111111111000",
        "0000000000000",
        "0000000111110",
        "0000000000000",
    ]


def test_remove_blinks_gap_at_clip_end_not_filled() -> None:
    active = mask("1111110")
    assert as_str(remove_blinks(active, min_on=1, min_off=3)) == ["1111110"]


def test_synchronize_onsets() -> None:
    active = mask(
        "00111111110000000",  # first onset of the grasp at frame 2
        "00001111110000000",  # 2 frames later -> moved to frame 2
        "00000000111000000",  # 6 frames later (beyond the window) -> unchanged
        "00000000000001110",  # a separate grasp; alone, unchanged
        "00000000000000110",  # 1 frame after that grasp's onset -> moved to frame 13
    )
    out = synchronize_onsets(active, window=3)
    assert as_str(out) == [
        "00111111110000000",
        "00111111110000000",
        "00000000111000000",
        "00000000000001110",
        "00000000000001110",
    ]


def test_synchronize_onsets_last_mode() -> None:
    """Mode "last" delays the group's onsets to its last onset and never adds contact."""
    active = mask(
        "00111111110000000",  # first onset of the grasp at frame 2 -> delayed to frame 4
        "00001111110000000",  # last onset of the group (2 frames after the first)
        "00000000111000000",  # 6 frames later (beyond the window) -> unchanged
        "00100000000000000",  # its first run ends before frame 4 -> unchanged (not deleted)
        "00000000000001110",  # a separate grasp; alone, unchanged
    )
    out = synchronize_onsets(active, window=3, mode="last")
    assert as_str(out) == [
        "00001111110000000",
        "00001111110000000",
        "00000000111000000",
        "00100000000000000",
        "00000000000001110",
    ]
    assert not (out & ~active).any()  # every active frame was measured
    with pytest.raises(ValueError):
        synchronize_onsets(active, window=3, mode="median")
    with pytest.raises(ValueError):
        PostprocessConfig(onset_sync_mode="median")


def test_default_sync_keeps_anchors_on_the_object() -> None:
    """Regression: the default clean-up must not create anchors far from the object.

    With onsets moved to the grasp's first onset, the sequentially closing power grasp got
    anchors up to 40 mm off the cylinder (pressure contact), and the App. D pseudo-object
    built from them swallowed the demonstrating hand by ~20 mm.
    """
    from extreme_motion_retargeting.contact import PrecomputedContact, anchors_from_source
    from extreme_motion_retargeting.human.synthetic import make_episode
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import PseudoObject

    ep = make_episode("power_cylinder", seed=0, contact_mode="pressure")
    anchors = anchors_from_source(ep.hand, PrecomputedContact(ep.weights, kind="pressure"))
    t, r = np.nonzero(anchors.active)
    inv = np.linalg.inv(ep.object_poses[t])
    local = np.einsum("nij,nj->ni", inv[:, :3, :3], anchors.c[t, r]) + inv[:, :3, 3]
    assert ep.obj.sdf(local).max() < 0.004  # pressure shell is 2 mm (+ chart smoothing)
    hull = PseudoObject.from_anchors(ep.hand, anchors)
    assert hull.human_penetration(ep.hand).max() < 0.005


def test_pre_roll() -> None:
    active = mask("0000111000011", "0110000000000")
    out = apply_pre_roll(active, 2)
    assert as_str(out) == ["0011111001111", "1110000000000"]
    assert as_str(apply_pre_roll(active, 0)) == as_str(active)


def test_postprocess_activity_order_and_config() -> None:
    cfg = PostprocessConfig.for_source("video")
    assert cfg.pre_roll > 0 and PostprocessConfig.for_source("pressure").pre_roll == 0
    n = cfg.frames(30.0)
    assert n == {"min_on": 3, "min_off": 3, "onset_sync": 6, "pre_roll": 3}
    active = mask(
        "000000001111101111111000",  # dropout at frame 13 is filled first
        "000000000001111111111000",  # onset 3 frames late -> synchronized to frame 8
        "010000000000000000000000",  # blink -> removed, so it does not trigger a pre-roll
    )
    # Default sync mode "last": the early onset is delayed to frame 11, then the 3-frame
    # video pre-roll moves both onsets back to frame 8.
    out = postprocess_activity(active, 30.0, cfg)
    assert as_str(out) == [
        "000000001111111111111000",
        "000000001111111111111000",
        "000000000000000000000000",
    ]
    # Mode "first": the late onset is moved forward to frame 8, then pre-rolled to 5.
    out = postprocess_activity(active, 30.0, replace(cfg, onset_sync_mode="first"))
    assert as_str(out) == [
        "000001111111111111111000",
        "000001111111111111111000",
        "000000000000000000000000",
    ]


def test_pre_roll_does_not_leave_blinks() -> None:
    """A gap kept by blink removal (>= min_off) but shortened below min_off by the pre-roll is filled."""
    cfg = PostprocessConfig.for_source("video")  # min_off = 3, pre_roll = 3 frames at 30 fps
    for gap in (4, 5):  # between min_off and min_off + pre_roll
        col = "0" * 5 + "1" * 10 + "0" * gap + "1" * 11 + "0" * 10
        out = postprocess_activity(mask(col), 30.0, cfg)
        assert as_str(out) == ["00" + "1" * (24 + gap) + "0" * 10]
        n = cfg.frames(30.0)
        np.testing.assert_array_equal(remove_blinks(out, n["min_on"], n["min_off"]), out)  # fixed point
    # A long gap survives, shortened by the pre-roll.
    out = postprocess_activity(mask("0" * 5 + "1" * 10 + "0" * 8 + "1" * 10), 30.0, cfg)
    assert as_str(out) == ["00" + "1" * 13 + "0" * 5 + "1" * 13]


def test_segment_breaks() -> None:
    active = np.ones(8, dtype=bool)
    breaks = np.zeros(8, dtype=bool)
    breaks[4] = True
    start, end = run_bounds(active, breaks)
    np.testing.assert_array_equal(start, [0, 0, 0, 0, 4, 4, 4, 4])
    np.testing.assert_array_equal(end, [4, 4, 4, 4, 8, 8, 8, 8])
    step = np.array([0.0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(segment_moving_average(step, active, 5, breaks), step)  # no leakage


def test_fill_runs() -> None:
    target = np.array([0, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
    measured = np.array([0, 1, 0, 0, 1, 0, 0, 1], dtype=bool)
    values = np.arange(8.0)[:, None] * [1.0, -1.0]
    out = fill_runs(values, measured, target)
    np.testing.assert_allclose(out[:, 0], [0, 1, 2, 3, 4, 0, 7, 7])  # interpolated, then held
    with pytest.raises(ValueError):
        fill_runs(values, np.zeros(8, bool), target)
