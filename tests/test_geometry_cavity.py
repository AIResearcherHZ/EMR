"""Tests for the cavity filling of open thin-walled meshes (extreme_motion_retargeting.geometry.cavity) and its use
in Eq. 18 (extreme_motion_retargeting.eval.metrics.evaluate_trajectory(penetration_solid=...))."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.contact import ContactAnchors
from extreme_motion_retargeting.eval.metrics import evaluate_trajectory, penetration_per_frame
from extreme_motion_retargeting.geometry.cavity import FilledSolid, cavity_fill, penetration_solid_per_frame

R_OUT, R_IN, HEIGHT, FLOOR = 0.040, 0.036, 0.100, 0.004


def open_cup() -> trimesh.Trimesh:
    """Open-top cup centred at the origin: 4 mm wall and floor, opening at z = +50 mm."""
    outer = trimesh.creation.cylinder(radius=R_OUT, height=HEIGHT, sections=48)
    inner = trimesh.creation.cylinder(radius=R_IN, height=HEIGHT, sections=48)
    inner.apply_translation([0.0, 0.0, FLOOR])
    cup = trimesh.boolean.difference([outer, inner], engine="manifold")
    assert cup.is_watertight
    return cup


@pytest.fixture(scope="module")
def cup() -> trimesh.Trimesh:
    return open_cup()


@pytest.fixture(scope="module")
def cup_solid(cup: trimesh.Trimesh) -> FilledSolid:
    return cavity_fill(cup)


def test_open_cup_is_filled(cup: trimesh.Trimesh, cup_solid: FilledSolid) -> None:
    assert cup_solid.cavity_ratio > 1.0
    centre = np.zeros((1, 1, 3))
    # The cup's centre is outside the shell (Eq. 18 against the shell: 0) but 36-40 mm deep
    # in the filled solid (nearest filled boundary: the side wall's outer face).
    assert penetration_per_frame(centre, cup)[0] == 0.0
    assert 0.034 < cup_solid.depth(centre[0])[0] < 0.041
    # A point in the wall: the shell caps it at half the wall thickness, the filled solid
    # measures it from the outer face.
    wall = np.array([[[R_OUT - 0.001, 0.0, 0.0]]])
    assert penetration_per_frame(wall, cup)[0] < 0.0011
    assert abs(cup_solid.depth(wall[0])[0] - 0.001) < 0.001
    # Outside the cup and above the opening: nothing.
    assert cup_solid.depth(np.array([[0.06, 0.0, 0.0], [0.0, 0.0, 0.06]])).max() == 0.0


def test_solid_and_handle_objects_are_not_filled() -> None:
    box = trimesh.creation.box((0.04, 0.03, 0.02))
    solid = cavity_fill(box)
    assert solid.cavity_ratio == 0.0
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.019, 0.019, size=(200, 3)) * [1.0, 0.75, 0.5]
    exact = np.array([penetration_per_frame(p[None, None], box)[0] for p in pts])
    assert np.abs(solid.depth(pts) - exact).max() < 1.2e-3
    # A ring (mug handle, torus): its hole stays empty.
    ring = trimesh.creation.torus(major_radius=0.03, minor_radius=0.006)
    filled = cavity_fill(ring)
    assert filled.cavity_ratio < 0.5 and filled.depth(np.zeros((1, 3)))[0] == 0.0


def test_npz_roundtrip_and_posed_penetration(cup_solid: FilledSolid, tmp_path: Path) -> None:
    np.savez(tmp_path / "s.npz", **cup_solid.to_npz_dict())
    with np.load(tmp_path / "s.npz") as data:
        back = FilledSolid.from_npz_dict(data)
    np.testing.assert_array_equal(back.filled, cup_solid.filled)
    assert back.cavity_ratio == cup_solid.cavity_ratio and back.pitch == cup_solid.pitch
    # Frame 0: cup at the origin; frame 1: cup moved 1 m away.
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, :3, 3] = [1.0, 0.0, 0.0]
    surface = np.zeros((2, 3, 3))
    surface[:, 1] = [0.5, 0.5, 0.5]
    pen = penetration_solid_per_frame(surface, back, poses)
    assert pen[0] > 0.034 and pen[1] == 0.0


def test_a_stale_cavity_fill_cache_entry_is_rebuilt(cup: trimesh.Trimesh, cup_solid: FilledSolid,
                                                     tmp_path: Path) -> None:
    """0.2.0 development builds sampled shells more coarsely than 0.1.9 (cavity depths moved by up to 0.4 mm) and
    wrote version-2 entries: the version must be past 2, and an entry of another version is never reused."""
    from extreme_motion_retargeting.eval import grab_bench
    from extreme_motion_retargeting.geometry.cavity import CAVITY_FILL_VERSION

    assert CAVITY_FILL_VERSION >= 3
    stale = cup_solid.to_npz_dict()
    stale["version"] = np.asarray(CAVITY_FILL_VERSION - 1)
    np.savez(tmp_path / "stale.npz", **stale)
    with np.load(tmp_path / "stale.npz") as data, pytest.raises(ValueError, match="stale"):
        FilledSolid.from_npz_dict(data)
    # scoring_solid: a stale file under the current key is replaced by a fresh fill
    grab_bench._SOLID_MEMO.clear()
    grab_bench.scoring_solid(cup, tmp_path, label="cup")
    (path,) = (tmp_path / grab_bench.SOLID_CACHE_SUBDIR).glob("cup_*.npz")
    np.savez(path.with_suffix(""), **stale)
    grab_bench._SOLID_MEMO.clear()
    solid = grab_bench.scoring_solid(cup, tmp_path, label="cup")
    np.testing.assert_array_equal(solid.filled, cup_solid.filled)
    with np.load(path) as data:
        assert int(data["version"]) == CAVITY_FILL_VERSION


def test_evaluate_trajectory_scores_the_filled_solid(cup: trimesh.Trimesh, cup_solid: FilledSolid) -> None:
    from extreme_motion_retargeting.robots import RobotHand

    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    q = torch.zeros(1, robot.dof)
    with torch.no_grad():
        sample = robot.hand_surface_world(robot.link_poses(q))[0, 0].double().numpy()
    pose = np.eye(4)
    pose[:3, 3] = sample  # a hand-surface sample at the centre of the cup's cavity
    anchors = ContactAnchors(["index_distal"], np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.zeros((1, 1)),
                             np.zeros((1, 1), bool), fps=30.0)
    shell = evaluate_trajectory(robot, q, anchors, object_mesh=cup, object_poses=pose[None])
    filled = evaluate_trajectory(robot, q, anchors, object_mesh=cup, object_poses=pose[None],
                                 penetration_solid=cup_solid)
    assert shell.meta["penetration_source"] == "mesh"
    assert filled.meta["penetration_source"] == "mesh+cavity_fill"
    assert filled.penetration_mm[0] >= shell.penetration_mm[0]
    assert shell.penetration_mm[0] < 5.0 < 30.0 < filled.penetration_mm[0]
    with pytest.raises(ValueError, match="object_mesh"):
        evaluate_trajectory(robot, q, anchors, penetration_solid=cup_solid)


def test_cavity_fill_keeps_the_uniform_subdivision(monkeypatch, cup: trimesh.Trimesh) -> None:
    """The shell sampling of the cavity fill does not follow geometry.mesh's budget (lowered to 1.5M triangles in
    0.2.0): with that budget at 0 the shell is still the uniform-subdivision one, as in 0.1.9."""
    from extreme_motion_retargeting.geometry import cavity as C
    from extreme_motion_retargeting.geometry import mesh as M

    lo, ref = C._shell_solid(cup, 2e-3)  # 2 mm voxels: the paths still differ (~300 voxels), 4x faster
    monkeypatch.setattr(M, "SUBDIVIDE_FACE_BUDGET", 0)
    lo2, occ = C._shell_solid(cup, 2e-3)
    np.testing.assert_array_equal(lo2, lo)
    np.testing.assert_array_equal(occ, ref)


def test_cavity_fill_grid_sampling_path(monkeypatch, cup: trimesh.Trimesh, cup_solid: FilledSolid) -> None:
    """The bounded sampling path (forced) rasterizes the same closed shell: the cup still gets
    filled, to within a voxel of the uniform-subdivision solid."""
    from extreme_motion_retargeting.geometry import cavity as C

    monkeypatch.setattr(C, "CAVITY_SUBDIVIDE_BUDGET", 0)
    grid = cavity_fill(cup)
    assert grid.cavity_ratio > 1.0
    centre = np.zeros((1, 3))
    assert abs(grid.depth(centre)[0] - cup_solid.depth(centre)[0]) <= 1e-3
