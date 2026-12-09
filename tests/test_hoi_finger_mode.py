"""hand_first ``finger_mode``: "frozen" (the body solver keeps the hand stage's fingers) runs; the 0.1.9 free-finger
modes "track" / "joint" raise a clear error naming the release line that has them; unknown modes raise."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.tasks.hoi.config import FINGER_MODES, FINGER_MODES_0_1, check_finger_mode


def test_finger_mode_check() -> None:
    check_finger_mode("frozen")
    assert set(FINGER_MODES_0_1) == set(FINGER_MODES) - {"frozen"}
    for mode in FINGER_MODES_0_1:
        with pytest.raises(ValueError, match=r"v0\.1\.9\.2"):
            check_finger_mode(mode)
    with pytest.raises(ValueError, match="unknown finger_mode"):
        check_finger_mode("free")


@pytest.mark.parametrize("mode", ["free", "track", "joint"])
def test_pipeline_rejects_unsupported_finger_modes(mode: str) -> None:
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    m = HOIPipeline("unitree_g1_sharpa_wave", {"finger_mode": mode})  # the setting is accepted ...
    with pytest.raises(ValueError, match="finger_mode"):
        m._setup()  # ... and refused before any solve


def test_frozen_fingers_are_the_hand_stage_fingers() -> None:
    """finger_mode "frozen": the output finger joints are the hand stage's fingers (clipped to the joint limits),
    copied onto both hands' columns; the body solve does not move them."""
    pytest.importorskip("frax")
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    m = HOIPipeline("unitree_g1_sharpa_wave", {"finger_mode": "frozen"})
    try:
        m._setup()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    T, nb = 5, len(m.body.joint_names)
    lo, hi = m.finger_limits
    rng = np.random.default_rng(0)
    fingers = lo + (hi - lo) * rng.uniform(-0.2, 1.2, size=(T, 2, lo.shape[1]))
    q_body = np.zeros((T, 7 + nb))
    q_body[:, 7:] = rng.standard_normal((T, nb))
    body = type("Body", (), {"q_body": q_body, "joint_names": m.body.joint_names})()
    q = m._merge(body, fingers)
    names = m.joint_names
    for k, side in enumerate(SIDES):
        for j, n in enumerate(m.hand_joint_names):
            col = 7 + names.index(m.hoi_cfg.hand_name(n, side))
            np.testing.assert_array_equal(q[:, col], np.clip(fingers[:, k, j], lo[k, j], hi[k, j]))
    for j, n in enumerate(m.body.joint_names):
        np.testing.assert_array_equal(q[:, 7 + names.index(n)], q_body[:, 7 + j])
