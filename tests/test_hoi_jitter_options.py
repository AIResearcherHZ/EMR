"""HOI jitter fixes (defaults since 0.1.9.2): the rest-hold ramp shape, the defaults, the off values that give the
former output, and the joint-limit rows of the trajectory smoothing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting.tasks.hoi.body_solver import BODY_DEFAULTS
from extreme_motion_retargeting.tasks.hoi.config import HOI_BODY_CONTACT_LOCK, HOIConfig, TwoStageConfig
from extreme_motion_retargeting.tasks.hoi.object_model import rest_hold

G1 = "unitree_g1_sharpa_wave"
JITTER_KEYS = (
    "stance_lock_frames",
    "stance_lock_settle",
    "stance_ramp_frames",
    "smooth_w_limit_deg",
    "rest_ramp",
    "rest_ramp_frames",
    "projection_median",
)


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
    """The jitter fixes are the defaults of hand_first (stance lock, limit rows, smooth rest hold) and of the body
    solver's projection (median 3); hand_first_fast keeps the former settings (not measured there)."""
    cfg = HOIConfig()
    assert (cfg.stance_lock_frames, cfg.stance_lock_settle, cfg.stance_ramp_frames) == (8, 5, 4)
    assert (cfg.rest_ramp, cfg.rest_ramp_frames) == ("smooth", 8)
    assert cfg.smooth_w_limit_deg == 30.0
    assert cfg.projection_median is None and BODY_DEFAULTS["projection_median"] == 3
    assert TwoStageConfig().projection_median is None  # None: BODY_DEFAULTS
    fast = HOIConfig.fast()
    assert (
        fast.stance_lock_frames,
        fast.rest_ramp,
        fast.rest_ramp_frames,
        fast.smooth_w_limit_deg,
        fast.projection_median,
    ) == (0, "linear", 4, 0.0, 0)


def test_former_behaviour_reachable_with_switches_off() -> None:
    """Every fix has an off value that gives the former output: the settings are accepted, and HOI keeps its
    locomotion-side contact weights (no stance target lock, no push-off speed gate) unless asked for the lock."""
    off = {
        "stance_lock_frames": 0,
        "rest_ramp": "linear",
        "rest_ramp_frames": 4,
        "smooth_w_limit_deg": 0.0,
        "projection_median": 0,
    }
    cfg = HOIConfig.from_dict(off)
    assert {k: getattr(cfg, k) for k in off} == off
    assert TwoStageConfig.from_dict({"projection_median": 0}).projection_median == 0
    assert HOI_BODY_CONTACT_LOCK["target_lock_frames"] == 0 and HOI_BODY_CONTACT_LOCK["speed_fade"] == 0.0


def test_body_solver_settings_per_method() -> None:
    """hand_first hands its jitter settings to the body solver; two_stage keeps the former stance hold, limit clip
    and linear rest-hold ramp, with the projection median of BODY_DEFAULTS."""
    from extreme_motion_retargeting.tasks.hoi.body_solver import settings
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIFastPipeline, HOIPipeline

    two = settings(G1, TwoStageConfig.from_dict(None, robot=G1).to_dict())
    assert {k: two[k] for k in JITTER_KEYS} == {
        "stance_lock_frames": 0,
        "stance_lock_settle": 5,
        "stance_ramp_frames": 4,
        "smooth_w_limit_deg": 0.0,
        "rest_ramp": "linear",
        "rest_ramp_frames": 4,
        "projection_median": 3,
    }
    hf = settings(G1, HOIPipeline(G1)._body_and_hand_cfg()[0])
    assert {k: hf[k] for k in JITTER_KEYS} == {
        "stance_lock_frames": 8,
        "stance_lock_settle": 5,
        "stance_ramp_frames": 4,
        "smooth_w_limit_deg": 30.0,
        "rest_ramp": "smooth",
        "rest_ramp_frames": 8,
        "projection_median": 3,
    }
    fast = settings(G1, HOIFastPipeline(G1)._body_and_hand_cfg()[0])
    assert (
        fast["stance_lock_frames"],
        fast["smooth_w_limit_deg"],
        fast["rest_ramp"],
        fast["rest_ramp_frames"],
        fast["projection_median"],
    ) == (0, 0.0, "linear", 4, 0)
    off = settings(G1, HOIPipeline(G1, {"stance_lock_frames": 0, "smooth_w_limit_deg": 0.0})._body_and_hand_cfg()[0])
    assert (off["stance_lock_frames"], off["smooth_w_limit_deg"]) == (0, 0.0)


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
    if shape == "linear":  # the function's default argument is the former linear ramp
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
