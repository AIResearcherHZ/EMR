"""Whole-clip grasp balance and pressure forces (App. A)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import lsq_linear

from extreme_motion_retargeting.contact import force_balance as fb
from extreme_motion_retargeting.contact.anchors import ContactAnchors, extract_anchors, region_activity
from extreme_motion_retargeting.contact.force_balance import (
    BalanceConfig,
    balance_forces,
    force_weighted_centroid,
    net_wrench,
    nominal_forces,
    nonnegative_lsq,
    pressure_forces,
)
from extreme_motion_retargeting.contact.postprocess import PostprocessConfig, postprocess_activity
from extreme_motion_retargeting.human.synthetic import make_episode

X = np.array([1.0, 0.0, 0.0])
PINCH = ([[-0.02, 0, 0], [0.02, 0, 0]], [X, -X])  # antipodal: thumb pushes +x, index pushes -x


def make_anchors(c: list, d: list, F, t_count: int = 6, names=None, active=None) -> ContactAnchors:
    """Static anchors repeated over ``t_count`` frames (``F`` may also be ``[T, R]``)."""
    r = len(c)
    names = names or ["thumb_distal", "index_distal", "middle_distal"][:r]
    F = np.asarray(F, float)
    return ContactAnchors(
        region_names=names,
        c=np.tile(np.asarray(c, float), (t_count, 1, 1)),
        d=np.tile(np.asarray(d, float), (t_count, 1, 1)),
        F=F if F.ndim == 2 else np.tile(F, (t_count, 1)),
        active=np.ones((t_count, r), dtype=bool) if active is None else active,
    )


def test_net_wrench_definition() -> None:
    a = make_anchors(*PINCH, [2.0, 6.0], t_count=1)
    force, torque = net_wrench(a)
    np.testing.assert_allclose(force[0], [-4.0, 0.0, 0.0])
    np.testing.assert_allclose(torque[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(force_weighted_centroid(a)[0], [0.01, 0.0, 0.0])


def test_unbalanced_antipodal_pinch_is_balanced() -> None:
    a = make_anchors(*PINCH, [2.0, 6.0])
    out = balance_forces(a, force_unit=1.0)  # raw already in newtons
    before = np.linalg.norm(net_wrench(a)[0], axis=-1)
    after = np.linalg.norm(net_wrench(out)[0], axis=-1)
    # With the total kept, the imbalance shrinks by 1 + 2 w^2 (BalanceConfig docstring).
    w = BalanceConfig().force_weight
    np.testing.assert_allclose(after, before / (1 + 2 * w**2), rtol=1e-6)
    assert np.all(after < before / 10)
    # Smallest correction that balances: both forces move towards the middle, total kept.
    np.testing.assert_allclose(out.F, [[3.9, 4.1]] * 6, atol=0.02)
    np.testing.assert_allclose(out.F.sum(axis=1), 8.0, rtol=1e-6)
    assert out.meta["force_unit"] == "N"
    assert out.meta["balance"]["converged"]
    assert out.meta["balance"]["net_force_after"] < out.meta["balance"]["net_force_before"]


def test_net_torque_is_balanced() -> None:
    # Net force is already zero, but the two fingers on the -x side are uneven, giving a torque.
    a = make_anchors([[-0.02, 0, 0], [0.02, 0, 0.01], [0.02, 0, -0.01]], [X, -X, -X], [4.0, 3.0, 1.0])
    out = balance_forces(a, force_unit=1.0)
    t_before = np.linalg.norm(net_wrench(a)[1], axis=-1)
    t_after = np.linalg.norm(net_wrench(out)[1], axis=-1)
    assert np.all(t_after < t_before / 4)
    assert np.all(np.abs(out.F[:, 1] - out.F[:, 2]) < 0.25 * 2.0)  # the uneven pair evens out
    np.testing.assert_allclose(out.F[:, 0], 4.0, atol=0.05)
    assert np.all(np.linalg.norm(net_wrench(out)[0], axis=-1) < 0.05)


def test_already_balanced_grasp_is_unchanged() -> None:
    # Both sides follow the same profile, so every frame is balanced and no correction is due.
    t_count = 40
    for period in (6, 15, 30):
        prof = 3.0 + np.sin(np.arange(t_count) * 2 * np.pi / period)
        F = np.stack([prof, prof], axis=1)
        out = balance_forces(make_anchors(*PINCH, F, t_count=t_count), force_unit=1.0, prior_window=1)
        np.testing.assert_allclose(out.F, F, atol=1e-9)


def test_release_does_not_move_earlier_forces() -> None:
    # Balanced 4 / 2 / 2 N tripod; the middle finger releases at frame 20 and the thumb rolls
    # in line with the index, so the remaining pinch is balanced at 2 / 2 N. Nothing must
    # change, before or after the release.
    t_count, release = 40, 20
    a = make_anchors([[-0.02, 0, 0], [0.02, 0, 0.01], [0.02, 0, -0.01]], [X, -X, -X], [4.0, 2.0, 2.0], t_count=t_count)
    a.c[release:, 0] = [-0.02, 0, 0.01]
    a.F[release:] = [2.0, 2.0, 0.0]
    a.active[release:, 2] = False
    a = ContactAnchors(a.region_names, a.c, a.d, a.F, a.active)
    out = balance_forces(a, force_unit=1.0)  # default prior window included
    np.testing.assert_allclose(out.F, a.F, atol=1e-9)


def test_correction_jumps_only_at_contact_set_changes() -> None:
    # Unbalanced pinch, then a third contact joins at frame 15: the correction may change at
    # the touchdown, but not ahead of it.
    t_count, touch = 30, 15
    c = [[-0.02, 0, 0], [0.02, 0, 0.0], [0.02, 0.0, 0.01]]
    F = np.tile([2.0, 6.0, 2.0], (t_count, 1))
    active = np.ones((t_count, 3), dtype=bool)
    active[:touch, 2] = False
    out = balance_forces(make_anchors(c, [X, -X, -X], F, t_count=t_count, active=active), force_unit=1.0)
    before, after = out.F[:touch], out.F[touch:]
    np.testing.assert_allclose(before, before[:1].repeat(touch, 0), atol=1e-9)
    np.testing.assert_allclose(after, after[:1].repeat(t_count - touch, 0), atol=1e-9)


def test_forces_stay_non_negative_with_active_bound() -> None:
    # Two collinear pushers (+x, 0.3 N and 5 N) against one (-x, 1 N): the smallest correction
    # that evens the two sides lowers both +x forces by the same amount, i.e. the 0.3 N one
    # below zero, unless the bound holds it.
    a = make_anchors([[-0.02, 0, 0], [0.02, 0, 0.0], [-0.025, 0.0, 0.0]], [X, -X, X], [0.3, 1.0, 5.0])
    cfg = BalanceConfig(force_unit=1.0, center_iterations=1)
    f0 = nominal_forces(a.F, a.active, cfg)
    a_mat, b = fb._balance_system(a.c, a.d, a.active, f0, force_weighted_centroid(a, f0), cfg)
    free = np.linalg.lstsq(a_mat.toarray(), b, rcond=None)[0]
    assert free.min() < -0.1  # the bound matters
    out = balance_forces(a, config=cfg)
    x = out.F[a.active]
    np.testing.assert_allclose(x[free < 0], 0.0, atol=1e-12)  # held at the bound
    ref = lsq_linear(a_mat.toarray(), b, bounds=(0, np.inf), method="bvls", tol=1e-14).x
    np.testing.assert_allclose(x, ref, atol=1e-8)
    assert np.all(np.linalg.norm(net_wrench(out)[0], axis=-1) < np.linalg.norm(net_wrench(a)[0], axis=-1))


def test_nonnegative_lsq_matches_bvls() -> None:
    rng = np.random.default_rng(3)
    a_mat = sp.random(120, 60, density=0.1, random_state=4) + sp.eye(120, 60)
    b = rng.normal(size=120)
    x, ok = nonnegative_lsq(a_mat, b)
    ref = lsq_linear(a_mat.toarray(), b, bounds=(0, np.inf), method="bvls", tol=1e-14).x
    assert ok and (x == 0).sum() > 10
    np.testing.assert_allclose(x, ref, atol=1e-9)
    # The lsq_linear fallback (taken when the active set does not settle) gives the same answer.
    x_fb, ok_fb = nonnegative_lsq(a_mat, b, max_iter=0)
    assert ok_fb
    np.testing.assert_allclose(x_fb, ref, atol=1e-9)


def test_synthetic_balance_is_optimal() -> None:
    """On a synthetic episode the balanced forces solve the stated problem exactly (dense BVLS)."""
    ep = make_episode("lateral_pinch_box", seed=0, contact_mode="binary")
    active = postprocess_activity(
        region_activity(ep.hand, ep.weights), ep.hand.fps, PostprocessConfig.for_source("video")
    )
    raw = extract_anchors(ep.hand, ep.weights, active=active)
    cfg = BalanceConfig(center_iterations=1)
    out = balance_forces(raw, config=cfg)
    f0 = nominal_forces(raw.F, raw.active, cfg)
    a_mat, b = fb._balance_system(raw.c, raw.d, raw.active, f0, force_weighted_centroid(raw, f0), cfg)
    ref = lsq_linear(a_mat.toarray(), b, bounds=(0, np.inf), method="bvls", tol=1e-14).x
    assert out.meta["balance"]["converged"]
    np.testing.assert_allclose(out.F[raw.active], ref, atol=1e-7)


def test_nominal_scale_when_source_has_no_force() -> None:
    a = make_anchors(*PINCH, [100.0, 100.0])  # vertex counts
    out = balance_forces(a, nominal_force=3.0)
    np.testing.assert_allclose(out.F, 3.0, atol=1e-6)
    out2 = balance_forces(a, raw_force=2 * a.F, nominal_force=3.0)
    np.testing.assert_allclose(out2.F, 3.0, atol=1e-6)  # scale-free in the raw unit


def test_single_contact_frames_are_not_driven_to_zero() -> None:
    active = np.ones((4, 2), dtype=bool)
    active[:, 1] = False
    a = make_anchors(*PINCH, [2.0, 6.0], t_count=4, active=active)
    out = balance_forces(a, force_unit=1.0)
    np.testing.assert_allclose(out.F[:, 0], 2.0, atol=1e-6)
    assert np.all(out.F[:, 1] == 0)


def test_prior_smoothing_and_correction_smoothness() -> None:
    rng = np.random.default_rng(0)
    t_count = 40
    raw = 3.0 + rng.normal(0, 0.5, (t_count, 2))
    a = make_anchors(*PINCH, raw, t_count=t_count)
    jump = lambda F: np.abs(np.diff(F, axis=0)).mean()  # noqa: E731
    # Without wrench terms and without the prior window the raw forces come back unchanged.
    plain = balance_forces(a, force_unit=1.0, prior_window=1, min_contacts=3)
    np.testing.assert_allclose(plain.F, raw, atol=1e-9)
    # The prior window (App. A step ii length) removes most of the raw-weight jitter.
    prior = balance_forces(a, force_unit=1.0, min_contacts=3)
    assert jump(prior.F) < 0.5 * jump(raw)
    # The correction that balances the jittery pinch is smooth when smooth_weight > 0.
    rough = balance_forces(a, force_unit=1.0, prior_window=1, smooth_weight=0.0)
    smooth = balance_forces(a, force_unit=1.0, prior_window=1, smooth_weight=5.0)
    assert jump(smooth.F - raw) < 0.5 * jump(rough.F - raw)
    assert np.all(smooth.F >= 0)


def test_empty_and_invalid() -> None:
    a = make_anchors([[0, 0, 0]], [X], [1.0], t_count=3, names=["palm"], active=np.zeros((3, 1), bool))
    out = balance_forces(a)
    assert np.all(out.F == 0)
    with pytest.raises(TypeError):
        balance_forces(a, not_a_weight=1.0)
    with pytest.raises(ValueError):
        balance_forces(a, np.zeros((2, 1)))
    assert BalanceConfig().nominal_force > 0


def test_pressure_forces() -> None:
    a = make_anchors(*PINCH, [2.0, 6.0], t_count=2)
    out = pressure_forces(a, scale=0.5)
    np.testing.assert_allclose(out.F, [[1.0, 3.0], [1.0, 3.0]])
    assert out.meta["force_unit"] == "N" and out.meta["pressure_scale"] == 0.5
    with pytest.raises(ValueError):
        pressure_forces(a, scale=0.0)
