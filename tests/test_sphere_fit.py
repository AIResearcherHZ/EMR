"""Collision sphere fitting (geometry/sphere_fit.py): coverage and inflation bounds on boxes, capsules
and spheres, union surface sampling, link fits with exact primitives, floor support points."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.geometry.sphere_fit import (
    CapsulePart,
    FitSettings,
    HullPart,
    SpherePart,
    box_vertices,
    capsule_spheres,
    capsule_surface_samples,
    coverage_gap,
    coverage_stats,
    cylinder_vertices,
    fit_link,
    fibonacci_directions,
    part_depth,
    support_points,
    union_surface_samples,
)

RNG = np.random.default_rng(0)


def _reach_beyond_box(centers: np.ndarray, radii: np.ndarray, half: np.ndarray) -> float:
    """Largest distance a sphere reaches beyond an axis-aligned box centered at the origin."""
    # Farthest point of sphere k outside the box along each axis direction (the box is convex: the
    # largest excess over the 6 faces bounds the excess distance from below and is exact on faces).
    excess = np.abs(centers) + radii[:, None] - half[None]
    return float(excess.max())


def test_box_fit_covers_within_tol_and_reaches_at_most_inflate():
    half = np.array([0.06, 0.03, 0.02])
    s = FitSettings(grid=0.005, inflate=0.003, tol=0.0015, target_frac=1.0, max_spheres=200, n_targets=6000,
                    n_check=20000)
    fit = fit_link([HullPart(box_vertices(half))], s)
    assert fit.report["inflation_bound_mm"] <= 3.0 + 1e-9
    assert _reach_beyond_box(fit.centers, fit.radii, half) <= 0.003 + 1e-9
    cov = fit.report["coverage"]
    # Every target was covered within tol (1.5 mm); between targets the independent check stays
    # within ~2 mm (the feet settings of scripts/setup/fit_collision_spheres.py rely on this margin).
    assert cov["frac_within_2mm"] > 0.998 and cov["under_max_mm"] < 2.5
    assert fit.kinds == ["hull"] * len(fit.radii)


def test_box_fit_respects_max_spheres_and_reports_undercoverage():
    half = np.array([0.1, 0.05, 0.05])
    fit = fit_link([HullPart(box_vertices(half))], FitSettings(max_spheres=3, target_frac=1.0))
    assert len(fit.radii) == 3
    assert fit.report["coverage"]["under_max_mm"] > 5.0


def test_capsule_spheres_contain_the_capsule():
    p0, p1, r = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.2]), 0.03
    c, rad = capsule_spheres(p0, p1, r, spacing=0.02)
    pts = capsule_surface_samples(p0, p1, r, 20000, RNG)
    assert coverage_gap(pts, c, rad).max() <= 1e-12
    s = np.linalg.norm(np.diff(c, axis=0), axis=1)
    assert s.max() <= 0.02 + 1e-12
    np.testing.assert_allclose(rad, np.sqrt(r ** 2 + (s[0] / 2) ** 2))


def test_exact_primitives_are_kept():
    parts = [SpherePart((0.1, 0.0, -0.03), 0.005), SpherePart((-0.05, 0.02, -0.03), 0.005),
             CapsulePart((0, 0, 0), (0, 0, 0.1), 0.02)]
    fit = fit_link(parts, FitSettings(capsule_spacing=0.01))
    assert fit.kinds[:2] == ["sphere", "sphere"] and set(fit.kinds[2:]) == {"capsule"}
    np.testing.assert_allclose(fit.centers[0], [0.1, 0.0, -0.03])
    assert fit.report["coverage"]["under_max_mm"] <= 1e-9
    assert fit.report["parts"] == {"sphere": 2, "capsule": 1, "hull": 0}


def test_union_samples_drop_points_inside_other_parts():
    a = HullPart(box_vertices([0.05, 0.05, 0.05]))
    b = HullPart(box_vertices([0.05, 0.05, 0.05], pos=[0.05, 0.0, 0.0]))
    pts = union_surface_samples([a, b], 8000, RNG)
    assert (part_depth(pts, a) <= 1e-4 + 1e-12).all() and (part_depth(pts, b) <= 1e-4 + 1e-12).all()
    # The union box spans x in [-0.05, 0.10]: no sample strictly inside.
    inner = (pts[:, 0] > -0.049) & (pts[:, 0] < 0.099) & (np.abs(pts[:, 1]) < 0.049) & (np.abs(pts[:, 2]) < 0.049)
    assert not inner.any()


def test_cylinder_prism_contains_the_cylinder():
    v = cylinder_vertices(0.025, 0.1, segments=32)
    part = HullPart(v)
    phi = RNG.random(5000) * 2 * np.pi
    z = RNG.uniform(-0.1, 0.1, 5000)
    side = np.stack([0.025 * np.cos(phi), 0.025 * np.sin(phi), z], axis=1)
    assert (part_depth(side, part) >= -1e-12).all()


def test_coverage_stats_units():
    st = coverage_stats(np.array([-0.001, 0.0005, 0.003]))
    assert st["frac_covered"] == pytest.approx(1 / 3)
    assert st["frac_within_1mm"] == pytest.approx(2 / 3)
    assert st["under_max_mm"] == pytest.approx(3.0)


def test_support_points_of_a_box_are_its_corners():
    corners = box_vertices([0.1, 0.05, 0.02], pos=[0.01, 0, -0.03])
    rng = np.random.default_rng(3)
    inner = rng.uniform(-1, 1, size=(200, 3)) * [0.09, 0.04, 0.01] + [0.01, 0, -0.03]
    verts = np.concatenate([inner, corners, (corners[:4] + corners[4:]) / 2])  # edge midpoints are not needed
    idx, rep = support_points(verts, tol=1e-4, n_dirs=5000, n_check=20000)
    np.testing.assert_allclose(np.sort(verts[idx], axis=0), np.sort(corners, axis=0))
    assert rep["points"] == 8 and rep["max_error_mm"] < 1e-9


def test_support_points_bound_the_hull_from_below_in_every_orientation():
    rng = np.random.default_rng(4)
    pts = rng.normal(size=(3000, 3)) * [0.08, 0.03, 0.02]  # a dense, rounded hull
    tol = 1e-3
    idx, rep = support_points(pts, tol=tol, n_dirs=20000, n_check=50000)
    assert 0 < rep["points"] < rep["hull_vertices"]
    dirs = fibonacci_directions(30000, offset=0.1)
    err = (dirs @ pts.T).max(axis=1) - (dirs @ pts[idx].T).max(axis=1)
    assert err.min() >= -1e-15 and err.max() < 1.2 * tol
    assert rep["max_error_mm"] < 1.2 * 1000 * tol


def test_fibonacci_directions_are_unit_and_spread():
    d = fibonacci_directions(1000)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.abs(d.mean(axis=0)).max() < 1e-2


def test_fit_script_rejects_write_config_outside_the_config_root(tmp_path):
    """--write-config with --out outside the package config root fails before writing anything (the
    robot config refers to the YAML relative to that root)."""
    import importlib.util

    from extreme_motion_retargeting import paths

    pytest.importorskip("mujoco")
    spec = importlib.util.spec_from_file_location("fit_collision_spheres",
                                                  paths.REPO_ROOT / "scripts" / "setup" / "fit_collision_spheres.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "g1.yml"
    with pytest.raises(SystemExit) as exc:
        script.main(["--robot", "unitree_g1", "--out", str(out), "--write-config"])
    assert exc.value.code == 2 and not out.exists()
