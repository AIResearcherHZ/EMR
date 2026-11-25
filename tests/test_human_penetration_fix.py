"""human.penetration_fix: object signed-distance grid and the MANO penetration correction."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid, PenetrationFixSettings, fixed_episode


def test_sdf_grid_of_a_box():
    box = trimesh.creation.box(extents=(0.06, 0.04, 0.02))
    grid = ObjectSDFGrid.build(box, spacing=0.002, margin=0.02, surface_samples=200000)
    f = grid.torch_sampler(torch.float64)
    pts = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.015], [0.04, 0.0, 0.0], [0.0, 0.0, 0.009]], dtype=torch.float64)
    sd = f(pts).numpy()
    np.testing.assert_allclose(sd, [-0.010, 0.005, 0.010, -0.001], atol=1.5e-3)
    assert sd[0] < 0 < sd[1]


def test_cached_grid_round_trip(tmp_path):
    box = trimesh.creation.box(extents=(0.03, 0.03, 0.03))
    a = ObjectSDFGrid.cached(box, tmp_path, spacing=0.003, margin=0.01, surface_samples=50000)
    b = ObjectSDFGrid.cached(box, tmp_path, spacing=0.003, margin=0.01, surface_samples=50000)
    assert len(list(tmp_path.glob("sdf_*.npz"))) == 1
    np.testing.assert_array_equal(a.values, b.values)


def _grab_ok() -> bool:
    try:
        from extreme_motion_retargeting.datasets.grab import resolve_grab_root
        from extreme_motion_retargeting.human.mano import resolve_mano_path

        return (resolve_grab_root(None) / "s1" / "train_play_1.npz").is_file() and resolve_mano_path(None).is_file()
    except Exception:
        return False


@pytest.mark.skipif(not _grab_ok(), reason="needs GRAB s1 and MANO")
def test_fix_reduces_hand_object_penetration(tmp_path):
    from extreme_motion_retargeting.datasets.grab import load_grab_sequence, resolve_grab_root

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        ep = load_grab_sequence("s1/train_play_1.npz", resolve_grab_root(None), hand_template="subject")
    ep = ep.select_frames(np.arange(60, 90))
    assert len(ep.mano_inputs["transl"]) == 30
    fixed, rep = fixed_episode(ep, PenetrationFixSettings(iters=150), cache_dir=tmp_path)
    assert rep["max_depth_mm_median_before"] > 3.0  # the GRAB hand sinks into the train
    assert rep["max_depth_mm_median_after"] < 0.5 * rep["max_depth_mm_median_before"]
    assert rep["translation_offset_mm_median"] < 3.0 and rep["rotation_offset_deg_median"] < 10.0
    assert fixed.hand.vertices.shape == ep.hand.vertices.shape and fixed.meta["penetration_fix"]["iters"] == 150
    assert np.abs(fixed.hand.vertices - ep.hand.vertices).max() < 0.03
