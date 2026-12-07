"""The optional locomotion output filter (``tasks/locomotion/postfilter.py``): pure NumPy / SciPy, no robot
model or data. The engine and CLI side is tested in ``tests/test_locomotion.py``."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.tasks.locomotion import smooth_trajectory
from extreme_motion_retargeting.tasks.locomotion.postfilter import DEFAULT_WINDOW

N = 6
LOWER, UPPER = np.full(N, -1.0), np.full(N, 1.0)


def trajectory(t: int = 240, seed: int = 0) -> np.ndarray:
    """A smooth walk-like trajectory ``[T, 7 + N]``: the root moves forward and turns, the joints swing."""
    s = np.arange(t) / 30.0
    rng = np.random.default_rng(seed)
    q = np.zeros((t, 7 + N))
    q[:, 0], q[:, 2] = 0.8 * s, 0.75 + 0.02 * np.sin(2 * np.pi * s)
    rot = Rotation.from_euler("zyx", np.stack([0.4 * s, 0.1 * np.sin(3 * s), 0.05 * np.cos(2 * s)], axis=1))
    q[:, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
    q[:, 7:] = 0.6 * np.sin(2 * np.pi * s[:, None] * rng.uniform(0.5, 1.5, N) + rng.uniform(0, 6, N))
    return q


def jerk(x: np.ndarray) -> float:
    return float(np.abs(np.diff(x, n=3, axis=0)).max())


def rotations(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(q[:, [4, 5, 6, 3]])


def test_one_frame_jerks_are_removed_and_the_motion_is_kept():
    clean = trajectory()
    q = clean.copy()
    frames = np.arange(20, 220, 17)
    q[frames, 7:] += 0.05 * np.where(np.arange(len(frames)) % 2 == 0, 1.0, -1.0)[:, None]  # one-frame joint jerks
    q[frames, 0] += 0.01  # and root pops
    out, stats = smooth_trajectory(q, LOWER, UPPER)
    assert out is not q and out.shape == q.shape and not stats["skipped"] and stats["frames"] == len(q)
    assert stats["window"] == DEFAULT_WINDOW and stats["floor_lift"] is False and stats["lift_max_mm"] == 0.0
    assert stats["self_collision_guard"] is False and stats["speed_guard"] is False
    assert stats["solved_frames_kept"] == 0
    assert jerk(out[:, 7:]) < 0.3 * jerk(q[:, 7:]) and jerk(out[:, :3]) < 0.3 * jerk(q[:, :3])
    assert np.abs(out[:, 7:] - clean[:, 7:]).max() < 0.04  # close to the motion without the 0.05 rad jerks
    assert np.degrees((rotations(out).inv() * rotations(clean)).magnitude()).max() < 0.05
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0, atol=1e-12)
    assert 0 < stats["joint_change_rms_deg"] < stats["joint_change_max_deg"] < np.degrees(0.05)
    assert 5.0 < stats["root_change_max_mm"] < 10.0


def test_joints_stay_within_their_limits():
    q = trajectory()
    q[:, 7] = np.clip(1.4 * np.sin(np.arange(len(q)) / 4.0), -1.0, 1.0)  # rides both limits: the filter overshoots
    out, _ = smooth_trajectory(q, LOWER, UPPER)
    assert out[:, 7:].min() >= -1.0 and out[:, 7:].max() <= 1.0
    assert np.count_nonzero(np.abs(out[:, 7]) == 1.0) > 0


def test_quaternion_signs_follow_the_input():
    q = trajectory()
    flipped = q.copy()
    flipped[100:, 3:7] *= -1.0  # the same rotations, the other sign from frame 100 on
    out, _ = smooth_trajectory(q, LOWER, UPPER)
    out_f, _ = smooth_trajectory(flipped, LOWER, UPPER)
    np.testing.assert_allclose(out_f[:100, 3:7], out[:100, 3:7], atol=1e-12)
    np.testing.assert_allclose(out_f[100:, 3:7], -out[100:, 3:7], atol=1e-12)


def test_floor_lift_keeps_the_lowest_point_at_or_above_the_solved_one():
    q = trajectory()
    q[:, 2] = 0.75
    q[np.arange(30, 200, 23), 2] += 0.02  # one-frame hops: the filter's side lobes dip below the standing height
    q[120:126, 2] -= 0.003  # the solved trajectory itself is 3 mm below the floor here

    def lowest(x: np.ndarray) -> np.ndarray:  # a robot whose lowest point is 0.75 m below its root
        return x[:, 2] - 0.75

    plain, _ = smooth_trajectory(q, LOWER, UPPER)
    assert lowest(plain).min() < -1e-3  # without the lift the filter goes through the floor
    out, stats = smooth_trajectory(q, LOWER, UPPER, lowest)
    floor = np.minimum(lowest(q), 0.0)
    assert (lowest(out) >= floor - 1e-12).all() and stats["below_solved_max_mm"] < 1e-9
    assert stats["floor_lift"] is True and 1.0 < stats["lift_max_mm"] < 5.0
    np.testing.assert_array_equal(out[:, [0, 1]], plain[:, [0, 1]])  # the lift is vertical only
    np.testing.assert_array_equal(out[:, 3:], plain[:, 3:])
    lift = out[:, 2] - plain[:, 2]
    assert lift.min() >= 0.0 and jerk(lift[:, None]) < 0.1 * jerk(q[:, 2:3])  # and adds no jerk of its own


def test_self_collision_guard_keeps_the_solved_frames_where_the_filter_would_collide():
    q = trajectory()
    q[:, 0] = 0.8 * np.arange(len(q)) / 30.0  # a straight line: the filter leaves it alone, so it names the frame
    q[:, 7] = 0.0
    windows = np.r_[60:62, 150:152]
    q[windows, 7] = 0.3  # two short moves away from a neighbour link: the filter flattens them into it

    def near(x: np.ndarray) -> np.ndarray:  # in those frames the two links touch when joint 0 is below 0.2
        frames = np.rint(x[:, 0] / 0.8 * 30.0).astype(int)
        return np.where(np.isin(frames, windows), x[:, 7] - 0.2, 1.0)

    calls: list[int] = []

    def self_distance(x: np.ndarray) -> np.ndarray:
        calls.append(len(x))
        return near(x)

    plain, plain_stats = smooth_trajectory(q, LOWER, UPPER)
    assert near(q).min() > 0.0 and near(plain).min() < -0.01  # the solved clip is free, the plain filter collides
    out, stats = smooth_trajectory(q, LOWER, UPPER, self_distance=self_distance)
    assert stats["self_collision_guard"] is True and stats["self_collision_frames_filtered"] == 4
    assert stats["solved_frames_kept"] == 4 and stats["speed_limit_frames_filtered"] == 0
    assert near(out).min() >= 0.0
    np.testing.assert_allclose(out[windows], q[windows], atol=1e-12)  # the solved frames, exactly
    far = np.r_[0:40, 80:130, 175:240]
    np.testing.assert_array_equal(out[far], plain[far])  # and the plain filter away from them
    assert calls[0] == len(q) and max(calls[1:]) < 60  # one full pass, then only the frames in question
    assert plain_stats["joint_change_max_deg"] > stats["joint_change_max_deg"]


def test_speed_guard_keeps_the_solved_frames_where_the_filter_would_exceed_the_limit():
    q = trajectory()
    q[:, 8:] *= 0.1  # the other joints: slow
    q[:, 7] = np.clip(0.1 * (np.arange(len(q)) - 100), 0.0, 0.9)  # a ramp at the speed limit: 0.1 rad per frame
    max_step = np.full(N, 0.1)
    step = lambda x: np.abs(np.diff(x[:, 7:], axis=0))  # noqa: E731
    assert step(q).max() <= 0.1 + 1e-12
    plain, _ = smooth_trajectory(q, LOWER, UPPER)
    assert step(plain).max() > 0.101  # the plain filter overshoots where the ramp starts and stops
    out, stats = smooth_trajectory(q, LOWER, UPPER, max_step=max_step)
    assert stats["speed_guard"] is True and stats["speed_limit_frames_filtered"] > 0
    assert 0 < stats["solved_frames_kept"] < 40
    assert step(out).max() <= 0.1 + 1e-9
    np.testing.assert_array_equal(out[:80], plain[:80])
    # a solved step above the limit is not held against the filter: only steps larger than it are
    fast = q.copy()
    fast[50, 8] += 0.5
    out, stats = smooth_trajectory(fast, LOWER, UPPER, max_step=max_step)
    assert (step(out) <= np.maximum(step(fast), 0.1) + 1e-9).all()


def test_short_clips_are_returned_unchanged():
    q = trajectory(DEFAULT_WINDOW + 1)
    out, stats = smooth_trajectory(q, LOWER, UPPER, lambda x: x[:, 2])
    np.testing.assert_array_equal(out, q)
    assert out is not q and stats["skipped"] is True and stats["frames"] == DEFAULT_WINDOW + 1


@pytest.mark.parametrize("kwargs, match", [({"window": 8}, "odd"), ({"window": 3, "order": 3}, "larger"),
                                           ({"envelope_sigma": 0.0}, "envelope_sigma")])
def test_invalid_settings_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        smooth_trajectory(trajectory(), LOWER, UPPER, **kwargs)
    with pytest.raises(ValueError, match="7"):
        smooth_trajectory(np.zeros((40, 5)), LOWER, UPPER)
