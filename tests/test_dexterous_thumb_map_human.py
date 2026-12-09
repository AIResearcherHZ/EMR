"""Eq. 8 map fitted on recorded hands (App. C protocol) and its use by the solver config."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from extreme_motion_retargeting.human.synthetic import PRESETS, make_episode
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
from extreme_motion_retargeting.tasks.dexterous.thumb_map import (
    ThumbAffineMap,
    fit_thumb_map_on_hands,
    human_thumb_data,
    solve_thumb_lstsq,
    thumb_features,
)
from extreme_motion_retargeting.tasks.dexterous.init import wrist_rotation
from extreme_motion_retargeting.robots import RobotHand


@pytest.fixture(scope="module")
def robot() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float64)


@pytest.fixture(scope="module")
def hands():
    presets = list(PRESETS)[:3]
    return [make_episode(p, seed=s).hand for p in presets for s in (0, 1)], [
        f"{p}/{s}" for p in presets for s in (0, 1)
    ]


def test_human_thumb_data_matches_lstsq_on_selected_frames(robot, hands) -> None:
    hs, _ = hands
    x, theta, cl = human_thumb_data(robot, hs[:2], frames_per_clip=5)
    assert x.shape == (10, 12) and theta.shape == (10, 5) and cl.tolist() == [0] * 5 + [1] * 5
    h = hs[0]
    idx = np.linspace(0, h.num_frames - 1, 5).round().astype(int)
    W_R = robot.rest_palm_frame().numpy()
    x_ref = thumb_features(h, wrist_rotation(h, W_R))[idx]
    np.testing.assert_allclose(x[:5], x_ref, atol=1e-9)
    np.testing.assert_allclose(theta[:5], solve_thumb_lstsq(robot, x_ref), atol=1e-6)


def test_fit_on_hands_records_protocol_and_heldout_error(robot, hands, tmp_path) -> None:
    hs, ids = hands
    m = fit_thumb_map_on_hands(robot, hs, ids, frames_per_clip=12, heldout=2, meta={"source": "test"})
    assert m.meta["source"] == "test" and m.meta["train_clips"] == ids and m.meta["frames_per_clip"] == 12
    assert m.meta["num_frames"] == 12 * len(hs)
    assert len(m.meta["heldout_clips"]) == 2 and m.meta["heldout_frames"] == 24
    assert m.meta["heldout_error_deg"]["mean"] < 10.0 and m.meta["train_error_deg"]["mean"] < 5.0
    path = m.save(tmp_path / "map")
    back = ThumbAffineMap.load(path)
    np.testing.assert_allclose(back.A, m.A)
    with pytest.raises(ValueError):
        fit_thumb_map_on_hands(robot, hs, ids[:-1])


def test_solver_config_thumb_map(robot, hands, tmp_path) -> None:
    hs, ids = hands
    m = fit_thumb_map_on_hands(robot, hs[:3], ids[:3], frames_per_clip=6, heldout=0)
    path = m.save(tmp_path / "grab_map.npz")
    solver = DexterousSetup(robot, SolverConfig(init_thumb_map=str(path)))
    np.testing.assert_allclose(solver.initializer.thumb_map.A, m.A)
    assert solver.initializer.thumb_mode == "affine"
    assert DexterousSetup(robot, SolverConfig()).initializer.thumb_mode == "affine"
