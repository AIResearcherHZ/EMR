"""HOI jitter fixes (defaults since 2026-12-08): the rest-hold ramp shape, the defaults, and the off values that give the
former output."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting.tasks.hoi.body_solver import BODY_DEFAULTS
from extreme_motion_retargeting.tasks.hoi.config import HOI_BODY_CONTACT_LOCK, HOIConfig, TwoStageConfig
from extreme_motion_retargeting.tasks.hoi.object_stage import rest_hold


def _clip(T: int, moving: list[tuple[int, int]], fps: float = 30.0) -> SimpleNamespace:
    """A human object at rest except on the ``moving`` frame ranges, where it moves 3 cm per frame."""
    p = np.zeros((T, 3))
    for a, b in moving:
        p[a:] += np.outer(np.clip(np.arange(T - a), 0, b - a), [0.03, 0.0, 0.0])
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, 3] = p
    return SimpleNamespace(object_poses=poses, fps=fps)


def _robot_poses(T: int, seed: int = 0) -> np.ndarray:
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, 3] = 0.002 * np.random.default_rng(seed).standard_normal((T, 3))
    return poses


def test_jitter_fixes_are_the_defaults() -> None:
    """The four jitter fixes (2026-12-08) are the defaults of hand_first / two_stage; hand_first_fast keeps the former
    settings (not measured there)."""
    cfg = HOIConfig()
    assert (cfg.stance_lock_frames, cfg.stance_lock_settle, cfg.stance_ramp_frames) == (8, 5, 4)
    assert (cfg.rest_ramp, cfg.rest_ramp_frames) == ("smooth", 8)
    assert cfg.smooth_w_limit_deg == 30.0
    assert BODY_DEFAULTS["projection_median"] == 3
    assert TwoStageConfig().projection_median is None  # None: BODY_DEFAULTS
    fast = HOIConfig.fast()
    assert (fast.stance_lock_frames, fast.rest_ramp, fast.rest_ramp_frames, fast.smooth_w_limit_deg) == (
        0, "linear", 4, 0.0)


def test_former_behaviour_reachable_with_switches_off() -> None:
    """Every fix has an off value that gives the former output: the settings are accepted and the former code path
    is the one selected (the former rest-hold ramp, no stance lock on top of HOI's contact lock, no limit rows, no
    projection median)."""
    off = {"stance_lock_frames": 0, "rest_ramp": "linear", "rest_ramp_frames": 4, "smooth_w_limit_deg": 0.0}
    cfg = HOIConfig.from_dict(off)
    assert {k: getattr(cfg, k) for k in off} == off
    assert TwoStageConfig.from_dict({"projection_median": 0}).projection_median == 0
    # HOI keeps its locomotion-side contact weights: no stance target lock and no push-off speed gate unless
    # stance_lock_frames asks for the lock
    assert HOI_BODY_CONTACT_LOCK["target_lock_frames"] == 0 and HOI_BODY_CONTACT_LOCK["speed_fade"] == 0.0


@pytest.mark.parametrize("shape", ["linear", "smooth"])
def test_rest_hold_ramp_weights(shape: str) -> None:
    # the human's object rests on frames 0-20 and 31-59 (it moves between them): two runs, each ramped
    clip, obj = _clip(60, [(20, 31)]), _robot_poses(60)
    out, info = rest_hold(clip, obj, 0.01, ramp=4, shape=shape)
    assert info["rest_hold_runs"] == 2
    for k in range(1, 5):
        f = 1.0 - k / 5 if shape == "linear" else 0.5 * (1.0 + np.cos(np.pi * k / 5))
        np.testing.assert_allclose(out[20 + k], f * out[20], atol=1e-15)
        np.testing.assert_allclose(out[31 - k], f * out[31], atol=1e-15)
    if shape == "linear":  # the function's default argument is the former linear ramp (two_stage's held object)
        np.testing.assert_array_equal(rest_hold(clip, obj, 0.01, ramp=4)[0], out)


def test_rest_hold_smooth_merges_speed_flicker() -> None:
    # a 1 mm flicker of the human's object at frame 30 splits its rest in two: "smooth" holds one run
    clip, obj = _clip(60, []), _robot_poses(60)
    clip.object_poses[30, 0, 3] += 0.001
    _, lin = rest_hold(clip, obj, 0.01, ramp=4)
    out, smo = rest_hold(clip, obj, 0.01, ramp=4, shape="smooth")
    assert lin["rest_hold_runs"] == 2 and smo["rest_hold_runs"] == 1
    held = obj[:, :3, 3] + out
    np.testing.assert_allclose(held, held[0][None].repeat(60, 0), atol=1e-12)


def test_rest_hold_rejects_unknown_shape() -> None:
    with pytest.raises(ValueError):
        rest_hold(_clip(20, []), _robot_poses(20), 0.01, shape="cosine")
