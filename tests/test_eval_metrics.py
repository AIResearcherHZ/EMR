"""Tests for extreme_motion_retargeting.eval.metrics: App. G metric definitions (Eqs. 15-18) on hand-built cases."""

import math

import numpy as np
import pytest
import torch
import trimesh
from extreme_motion_retargeting.contact import ContactAnchors
from extreme_motion_retargeting.eval import (
    AnchorFrameRecords,
    ClipMetrics,
    aggregate,
    combine_beds,
    evaluate_trajectory,
    format_table,
    link_visual_watertight,
)
from extreme_motion_retargeting.eval.metrics import _MeshQuery, _eval_data
from extreme_motion_retargeting.geometry.mesh import point_mesh_distance
from extreme_motion_retargeting.human.regions import REGIONS
from extreme_motion_retargeting.robots import RobotHand

DT = torch.float64


@pytest.fixture(scope="module")
def hand() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=DT)


def _q(hand: RobotHand, omega=(0.0, 0.0, 0.0), t=(0.0, 0.0, 0.0), **joints: float) -> np.ndarray:
    theta = np.zeros(hand.n_joints)
    for name, value in joints.items():
        theta[hand.joint_index[name]] = value
    return np.concatenate([np.asarray(t, float), np.asarray(omega, float), theta])[None]


# A non-trivial pose: rotated, translated wrist and a moderately flexed index finger.
POSE = dict(
    omega=(0.3, -0.5, 0.2),
    t=(0.1, -0.05, 0.2),
    right_index_MCP_FE=0.4,
    right_index_PIP=0.5,
    right_index_DIP=0.3,
)


def _anchors(regions, c, d, F=None) -> ContactAnchors:
    """Anchors over the full 18-region axis with ``regions[t]`` active in frame ``t``."""
    T = len(regions)
    R = len(REGIONS)
    cc, dd, ff, act = np.zeros((T, R, 3)), np.zeros((T, R, 3)), np.zeros((T, R)), np.zeros((T, R), bool)
    for t, region in enumerate(regions):
        r = REGIONS.index(region)
        cc[t, r], dd[t, r], act[t, r] = c[t], d[t], True
        ff[t, r] = 1.0 if F is None else F[t]
    return ContactAnchors(list(REGIONS), cc, dd, ff, act)


def _pad_world(hand: RobotHand, q: np.ndarray, link: str):
    f = hand.pad_index[link]
    poses = hand.link_poses(torch.as_tensor(q, dtype=DT))
    p = hand.pad_points_world(poses)[0, f].numpy()
    n = hand.pad_normals_world(poses)[0, f].numpy()
    pal = (hand.pad_palmar_mask[f] & hand.pad_valid[f]).numpy()
    valid = hand.pad_valid[f].numpy()
    return f, p, n, pal, valid, poses


def _apex_sample(hand: RobotHand, f: int, palmar: np.ndarray) -> int:
    """Palmar pad sample of the index distal pad nearest its apex (a flat, central spot)."""
    apex = hand.apex_local[1].numpy()
    pts = hand.pad_points_local[f].numpy()
    d = np.linalg.norm(pts - apex, axis=1)
    d[~palmar] = np.inf
    return int(d.argmin())


def test_visual_meshes_and_exact_distance(hand):
    wt = link_visual_watertight(hand)
    assert wt["right_index_DP"] and wt["right_index_elastomer"]  # exact ray test on fingertips
    assert not wt["right_index_PP"]  # open STL -> winding-number fallback
    geom = _eval_data(hand).links[hand.pad_index["right_index_MP"]]
    rng = np.random.default_rng(0)
    pts = rng.uniform(geom.query.lower - 0.02, geom.query.upper + 0.02, size=(200, 3))
    mesh = geom.components[0].mesh
    ref, _, _ = point_mesh_distance(pts, mesh.vertices, mesh.faces)
    np.testing.assert_allclose(geom.query.distance(pts), ref, atol=1e-12)


def test_anchor_on_palmar_sample_is_established_correct_in_cone(hand):
    q = _q(hand, **POSE)
    f, p, n, pal, _, _ = _pad_world(hand, q, "right_index_DP")
    s = _apex_sample(hand, f, pal)
    offsets = [0.0, 0.001, 0.003]
    c = np.stack([p[s] + o * n[s] for o in offsets] + [p[s]])
    d = np.stack([n[s]] * 3 + [-n[s]])  # last frame: flipped push direction
    q_all = np.repeat(q, len(c), axis=0)
    res = evaluate_trajectory(hand, q_all, _anchors(["index_distal"] * len(c), c, d))
    r = res.records
    assert len(r) == 4 and list(r.frame) == [0, 1, 2, 3] and set(r.pad) == {f}
    assert r.regions[0] == ("index_distal",) and r.finger[0] == "index"
    # On the sample: established, correct region and pad, in-cone, zero gap.
    assert r.nearest_sample[0] == s and r.nearest_sample_palmar[0]
    assert r.gap_mm[0] < 0.05
    assert r.established[0] and r.correct_region[0] and r.correct_pad[0] and r.in_cone[0]
    assert r.cos_normal[0] == pytest.approx(1.0, abs=1e-9)
    # 1 mm outward: still within delta_c = 2 mm.
    assert r.gap_mm[1] == pytest.approx(1.0, abs=0.1)
    assert r.established[1] and r.in_cone[1] and not r.inside[1]
    # 3 mm outward: outside M_f and beyond delta_c.
    assert r.gap_mm[2] == pytest.approx(3.0, abs=0.2)
    assert not r.inside[2] and not r.established[2] and not r.in_cone[2] and not r.correct_region[2]
    # Flipped push direction: established, but the signed cone test fails (Eq. 16).
    assert r.established[3] and r.cos_normal[3] == pytest.approx(-1.0, abs=1e-9) and not r.in_cone[3]
    s_ = res.summary()
    assert s_["contact_rate"] == pytest.approx(0.75)
    assert s_["in_cone_rate"] == pytest.approx(0.5)
    assert s_["in_cone_given_contact"] == pytest.approx(2 / 3)
    assert res.penetration_mm is None and res.frame_has_anchor.all()


def test_contact_at_5mm_rescoring(hand):
    """ClipMetrics.with_delta_c: the same rows re-scored with a 5 mm tolerance (contact@5)."""
    from extreme_motion_retargeting.eval.metrics import pad_finger_labels

    q = _q(hand, **POSE)
    f, p, n, pal, _, _ = _pad_world(hand, q, "right_index_DP")
    s = _apex_sample(hand, f, pal)
    offsets = [0.0, 0.003, 0.0045, 0.007]
    c = np.stack([p[s] + o * n[s] for o in offsets])
    res = evaluate_trajectory(hand, np.repeat(q, len(c), axis=0), _anchors(["index_distal"] * len(c), c,
                                                                             np.stack([n[s]] * len(c))))
    pf = pad_finger_labels(hand)
    same = res.with_delta_c(0.002, pf)
    for k in ("established", "in_cone", "correct_region", "correct_pad", "within_delta"):
        np.testing.assert_array_equal(getattr(same.records, k), getattr(res.records, k))
    at5 = res.with_delta_c(0.005, pf)
    assert list(res.records.established) == [True, False, False, False]
    assert list(at5.records.established) == [True, True, True, False]
    assert list(at5.records.in_cone) == [True, True, True, False]
    assert at5.summary()["contact_rate"] == pytest.approx(0.75) and at5.delta_c == 0.005
    np.testing.assert_array_equal(at5.records.gap_mm, res.records.gap_mm)


def test_dorsal_anchor_fails_palmar_check(hand):
    q = _q(hand, **POSE)
    f, p, n, pal, valid, poses = _pad_world(hand, q, "right_index_DP")
    palmar_dir = hand.palmar_dir_world(poses)[0, f].numpy()
    cand = np.flatnonzero(valid & ~pal & (n @ palmar_dir < -0.9))
    assert len(cand) > 0
    s = cand[0]
    res = evaluate_trajectory(hand, q, _anchors(["index_distal"], p[s][None], n[s][None]))
    r = res.records
    assert r.gap_mm[0] < 0.05  # on the surface ...
    assert r.nearest_sample[0] == s and not r.nearest_sample_palmar[0]  # ... of the dorsal face
    assert not r.established[0] and not r.correct_region[0] and not r.in_cone[0]
    # Why the grouped reading is the default: an anchor on the dorsal surface passes the
    # inside test (boundary point), so the alternative reading would count a dorsal press.
    if r.inside[0]:
        assert r.established_sentence[0]


def test_anchor_inside_link_is_established(hand):
    """Eq. 15: inside M_f counts even when the surface is more than delta_c away."""
    q = _q(hand, **POSE)
    for link in ("right_index_DP", "right_index_MP"):  # watertight (ray test) / open (winding)
        _, p, n, pal, _, _ = _pad_world(hand, q, link)
        idx = np.flatnonzero(pal)[::3]
        c = p[idx] - 0.003 * n[idx]  # 3 mm beneath the palmar pad surface
        region = "index_distal" if link.endswith("DP") else "index_middle"
        q_all = np.repeat(q, len(idx), axis=0)
        r = evaluate_trajectory(hand, q_all, _anchors([region] * len(idx), c, n[idx])).records
        deep = r.gap_mm > 2.2
        assert deep.sum() >= 3
        assert r.inside[deep].mean() > 0.9
        # Default (grouped) reading of Eq. 15: (inside OR within) AND palmar.
        np.testing.assert_array_equal(r.established, (r.inside | (r.gap_mm <= 2.0)) & r.nearest_sample_palmar)
        np.testing.assert_array_equal(r.established, r.established_grouped)
        np.testing.assert_array_equal(
            r.established_sentence, r.inside | ((r.gap_mm <= 2.0) & r.nearest_sample_palmar)
        )
        assert (r.established & deep & r.inside).any()
        # The same points pushed 3 mm outward instead are outside and not established.
        r_out = evaluate_trajectory(hand, q_all, _anchors([region] * len(idx), p[idx] + 0.003 * n[idx], n[idx]))
        assert not r_out.records.inside.any()


def test_anchor_nearest_other_finger_fails_correct_region(hand):
    # Index and middle fingertips adducted into each other (MCP_AA > 0 moves toward the
    # pinky on SHARPA): middle elastomer samples lie inside or within 2 mm of the index DP.
    q = _q(hand, right_index_MCP_AA=0.1, right_middle_MCP_AA=-0.1)
    _, p, n, pal, _, _ = _pad_world(hand, q, "right_middle_DP")
    idx = np.flatnonzero(pal)
    q_all = np.repeat(q, len(idx), axis=0)
    r = evaluate_trajectory(hand, q_all, _anchors(["index_distal"] * len(idx), p[idx], n[idx])).records
    est = r.established
    assert est.sum() >= 10  # graded against the index DP: established
    assert (r.nearest_palmar_pad[est] == hand.pad_index["right_middle_DP"]).all()
    assert not r.correct_region[est].any() and not r.correct_pad[est].any()
    # Control: the same anchors assigned to the middle finger are in the correct region.
    # (Only the elastomer samples: a few DP collision samples near the joint lie 2-3.6 mm
    # outside the DP *visual* mesh M_f, so even an anchor on them is not established.)
    r2 = evaluate_trajectory(hand, q_all, _anchors(["middle_distal"] * len(idx), p[idx], n[idx])).records
    tactile = hand.pad_tactile_mask[hand.pad_index["right_middle_DP"]].numpy()[idx]
    assert tactile.sum() > 50
    assert r2.established[tactile].all() and r2.correct_region[tactile].all() and r2.correct_pad[tactile].all()
    assert (r2.correct_region == r2.established).all()


def test_pad_level_differs_from_finger_level(hand):
    # Index DP palmar samples near the DIP, assigned to index_middle (the MP link).
    q = _q(hand, right_index_PIP=0.5, right_index_DIP=0.5)
    _, p, n, pal, _, _ = _pad_world(hand, q, "right_index_DP")
    idx = np.flatnonzero(pal)
    q_all = np.repeat(q, len(idx), axis=0)
    r = evaluate_trajectory(hand, q_all, _anchors(["index_middle"] * len(idx), p[idx], n[idx])).records
    est = r.established
    assert est.any()
    assert r.correct_region[est].all()  # same finger
    assert not r.correct_pad[est].any()  # but the nearest palmar pad is the DP


def test_palm_regions_merged_like_solver(hand):
    q = _q(hand)
    f, p, n, pal, _, _ = _pad_world(hand, q, "right_hand_C_MC")
    i, j = np.flatnonzero(pal)[[0, 50]]
    R = len(REGIONS)
    c, d, F, act = np.zeros((1, R, 3)), np.zeros((1, R, 3)), np.zeros((1, R)), np.zeros((1, R), bool)
    for region, s, force in (("palm", i, 1.0), ("upper_palm", j, 3.0)):
        r = REGIONS.index(region)
        c[0, r], d[0, r], F[0, r], act[0, r] = p[s], n[s], force, True
    res = evaluate_trajectory(hand, q, ContactAnchors(list(REGIONS), c, d, F, act))
    rec = res.records
    assert len(rec) == 1 and rec.pad[0] == f and rec.finger[0] == "palm"
    assert set(rec.regions[0]) == {"palm", "upper_palm"} and rec.force[0] == pytest.approx(4.0)
    # Graded at the force-weighted centroid (App. D), as RobotHand.merge_region_anchors gives.
    c_pad, *_ = hand.merge_region_anchors(list(REGIONS), c, d, F, act)
    centroid = (1.0 * p[i] + 3.0 * p[j]) / 4.0
    np.testing.assert_allclose(c_pad[0, f], centroid, atol=1e-12)
    geom = _eval_data(hand).links[f]
    T = hand.link_poses(torch.as_tensor(q, dtype=DT))[0, hand.link_index["right_hand_C_MC"]].numpy()
    local = (centroid - T[:3, 3]) @ T[:3, :3]
    assert rec.gap_mm[0] == pytest.approx(1e3 * geom.query.distance(local[None])[0], abs=1e-9)


def test_penetration_of_sphere_into_fingertip(hand):
    q = _q(hand)
    poses = hand.link_poses(torch.as_tensor(q, dtype=DT))
    apex = hand.apex_world(poses)[0, 1].numpy()
    belly = hand.belly_world(poses)[0, 1].numpy()
    radius, depth = 0.008, 0.003
    centre = apex + (radius - depth) * belly
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=radius)  # object frame
    obj_poses = np.stack([np.eye(4), np.eye(4)])
    obj_poses[0, :3, 3] = centre
    obj_poses[1, :3, 3] = centre + np.array([0.5, 0.0, 0.0])  # far away: no contact
    q2 = np.repeat(q, 2, axis=0)
    anchors = _anchors(["index_distal"], apex[None], belly[None])
    anchors = ContactAnchors(
        anchors.region_names,
        np.repeat(anchors.c, 2, 0),
        np.repeat(anchors.d, 2, 0),
        np.repeat(anchors.F, 2, 0),
        np.array([[True if r == REGIONS.index("index_distal") else False for r in range(len(REGIONS))], [False] * 18]),
    )
    res = evaluate_trajectory(hand, q2, anchors, object_mesh=sphere, object_poses=obj_poses)
    pen = res.penetration_mm
    # Analytic depth of the discrete hand-surface samples into the true sphere.
    surf = hand.hand_surface_world(poses)[0].numpy()
    analytic = 1e3 * max(0.0, (radius - np.linalg.norm(surf - centre, axis=1)).max())
    assert pen[0] == pytest.approx(analytic, abs=0.02)  # icosphere facets: < 5 um
    assert pen[0] == pytest.approx(1e3 * depth, abs=0.75)  # 3 mm sample spacing
    assert pen[1] == 0.0
    s = res.summary()
    assert s["pen_mm_median"] == pytest.approx(pen[0])  # only frame 0 carries an anchor
    assert s["pen_mm_median_all_frames"] == pytest.approx(0.5 * pen[0])
    assert s["pen_mm_max"] == pytest.approx(pen[0])
    # A world-frame (static) mesh gives the same depth.
    static = sphere.copy().apply_translation(centre)
    res2 = evaluate_trajectory(hand, q, _anchors(["index_distal"], apex[None], belly[None]), object_mesh=static)
    assert res2.penetration_mm[0] == pytest.approx(pen[0], abs=1e-9)


def _records(est, rr, ic, gap, frames=None, rp=None) -> AnchorFrameRecords:
    est, rr, ic = (np.asarray(x, bool) for x in (est, rr, ic))
    n = len(est)
    rp = rr if rp is None else np.asarray(rp, bool)
    z = np.zeros(n)
    zi = np.zeros(n, dtype=np.int64)
    return AnchorFrameRecords(
        frame=np.arange(n) if frames is None else np.asarray(frames),
        pad=zi,
        pad_link=["l"] * n,
        regions=[("index_distal",)] * n,
        finger=["index"] * n,
        force=z + 1,
        inside=np.zeros(n, bool),
        gap_mm=np.asarray(gap, float),
        within_delta=est,
        nearest_sample=zi,
        nearest_sample_dist_mm=z,
        nearest_sample_palmar=est,
        established=est,
        established_sentence=est,
        established_grouped=est,
        cos_normal=z,
        in_cone=ic,
        nearest_palmar_pad=zi,
        nearest_palmar_dist_mm=z,
        correct_region=rr,
        correct_pad=rp,
    )


def test_aggregate_pooling_math():
    a = ClipMetrics(
        records=_records([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1.0, 2.0, 3.0, 10.0]),
        num_frames=5,
        frame_has_anchor=np.array([1, 1, 1, 1, 0], bool),
        penetration_mm=np.array([1.0, 2.0, 3.0, 4.0, 100.0]),
    )
    b = ClipMetrics(
        records=_records([1, 1], [1, 1], [0, 1], [0.5, 0.7], rp=[1, 0]),
        num_frames=2,
        frame_has_anchor=np.array([1, 1], bool),
        penetration_mm=np.array([0.0, 6.0]),
    )
    c = ClipMetrics(  # video-like clip: no object, so no penetration
        records=_records([0], [0], [0], [20.0]),
        num_frames=1,
        frame_has_anchor=np.array([True]),
        penetration_mm=None,
    )
    agg = aggregate([a, b, c])
    assert agg["n_anchor_frames"] == 7 and agg["n_established"] == 4
    assert agg["contact_rate"] == pytest.approx(4 / 7)
    assert agg["correct_region_rate"] == pytest.approx(3 / 7)
    assert agg["correct_pad_rate"] == pytest.approx(2 / 7)
    assert agg["in_cone_rate"] == pytest.approx(3 / 7)
    assert agg["region_given_contact"] == pytest.approx(3 / 4)
    assert agg["in_cone_given_contact"] == pytest.approx(3 / 4)
    # Tab. 1: pooled median of all 7 gaps; App. E: mean of per-clip medians; Tab. 8: median.
    assert agg["gap_mm_pooled_median"] == pytest.approx(np.median([1, 2, 3, 10, 0.5, 0.7, 20]))
    assert agg["gap_mm_clip_median_mean"] == pytest.approx(np.mean([2.5, 0.6, 20.0]))
    assert agg["gap_mm_clip_median_median"] == pytest.approx(2.5)
    # Penetration over the 2 clips with an object; anchor frames only vs. all frames.
    assert agg["n_pen_clips"] == 2 and agg["n_pen_frames"] == 6
    assert agg["pen_mm_pooled_median"] == pytest.approx(np.median([1, 2, 3, 4, 0, 6]))
    assert agg["pen_mm_pooled_median_all_frames"] == pytest.approx(np.median([1, 2, 3, 4, 100, 0, 6]))
    assert agg["pen_mm_clip_max_mean"] == pytest.approx(np.mean([100.0, 6.0]))
    assert agg["pen_mm_clip_median_median"] == pytest.approx(np.median([2.5, 3.0]))
    assert len(agg["per_clip"]) == 3 and agg["per_clip"][2]["pen_mm_max"] is None

    # Tab. 1 / Tab. 8 mm rows: median over clips of the per-clip median.
    assert agg["gap_mm_tab1"] == agg["gap_mm_clip_median_median"]
    assert agg["pen_mm_tab1"] == agg["pen_mm_clip_median_median"]

    # Combining beds (Tab. 1 glove + mocap): pooled counts, anchor-frame weighted Tab. 1 gap,
    # per-clip statistics recomputed from the merged clips.
    a1, a2 = aggregate([a]), aggregate([b, c])
    both = combine_beds([a1, a2])
    assert both["contact_rate"] == pytest.approx(agg["contact_rate"])
    assert both["region_given_contact"] == pytest.approx(agg["region_given_contact"])
    expected_gap = (4 * a1["gap_mm_tab1"] + 3 * a2["gap_mm_tab1"]) / 7
    assert both["gap_mm_tab1"] == pytest.approx(expected_gap)
    for key in ("gap_mm_clip_median_mean", "gap_mm_clip_median_median", "pen_mm_clip_max_mean",
                "pen_mm_clip_median_median"):
        assert both[key] == pytest.approx(agg[key]), key
    assert both["gap_mm_pooled_median"] is None  # not recoverable from bed summaries

    empty = aggregate([])
    assert empty["n_anchor_frames"] == 0 and math.isnan(empty["contact_rate"])
    assert empty["pen_mm_pooled_median"] is None


def test_format_table_layouts():
    clip = ClipMetrics(
        records=_records([1, 0], [1, 0], [0, 0], [1.0, 3.0]),
        num_frames=2,
        frame_has_anchor=np.ones(2, bool),
        penetration_mm=np.array([2.0, 4.0]),
    )
    no_obj = ClipMetrics(
        records=_records([1, 1], [1, 1], [1, 1], [0.5, 0.5]),
        num_frames=2,
        frame_has_anchor=np.ones(2, bool),
        penetration_mm=None,
    )
    results = {"CARD": aggregate([clip]), "DexPilot": aggregate([no_obj])}
    tab = format_table(results)
    lines = tab.splitlines()
    assert lines[0] == "| Metric | CARD | DexPilot |"
    assert [ln.split("|")[1].strip() for ln in lines[2:]] == [
        "Contact rate (%) ↑",
        "Correct region (%) ↑",
        "In-cone (%) ↑",
        "Gap (mm) ↓",
        "Penetration (mm) ↓",
    ]
    assert lines[2] == "| Contact rate (%) ↑ | 50.0 | 100.0 |"
    assert lines[5] == "| Gap (mm) ↓ | 2.00 | 0.50 |"
    assert lines[6] == "| Penetration (mm) ↓ | 3.00 | – |"
    abl = format_table(results, protocol="ablation", extra_rows=[("Correct pad (%)", "correct_pad_rate", "rate")])
    rows = abl.splitlines()
    assert rows[0].startswith("| Variant | Contact (%) ↑ | Region \\| contact (%) ↑")
    assert rows[2] == "| CARD | 50.0 | 100.0 | 0.0 | 2.00 | 4.00 | 50.0 |"
    # Every row has the same number of unescaped cell separators.
    counts = {r.replace("\\|", "").count("|") for r in rows}
    assert len(counts) == 1
    with pytest.raises(ValueError):
        format_table(results, protocol="nope")


def test_speed_and_consistency_on_trajectory(hand):
    """~100 frames x 10 anchors stays fast; float32 and float64 robots agree."""
    rng = np.random.default_rng(1)
    T = 100
    theta = hand.q_lower.numpy() + rng.uniform(0.1, 0.6, size=(T, hand.n_joints)) * (
        hand.q_upper - hand.q_lower
    ).numpy()
    q = np.concatenate([np.zeros((T, 3)), rng.normal(0, 0.3, (T, 3)), theta], axis=1)
    poses = hand.link_poses(torch.as_tensor(q, dtype=DT))
    pw, nw = hand.pad_points_world(poses).numpy(), hand.pad_normals_world(poses).numpy()
    R = len(REGIONS)
    c, d, F, act = np.zeros((T, R, 3)), np.zeros((T, R, 3)), np.ones((T, R)), np.zeros((T, R), bool)
    for t in range(T):
        for r in rng.choice(15, 10, replace=False):  # finger regions only: one pad each
            f = hand.region_pad_index[REGIONS[r]]
            s = rng.choice(np.flatnonzero(hand.pad_valid[f].numpy()))
            c[t, r] = pw[t, f, s] + nw[t, f, s] * rng.uniform(-0.002, 0.006)
            d[t, r], act[t, r] = nw[t, f, s], True
    anchors = ContactAnchors(list(REGIONS), c, d, F, act)
    import time

    start = time.perf_counter()
    res = evaluate_trajectory(hand, q, anchors)
    elapsed = time.perf_counter() - start
    assert len(res.records) == 1000
    assert elapsed < 20.0
    hand32 = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    res32 = evaluate_trajectory(hand32, q, anchors)
    np.testing.assert_allclose(res32.records.gap_mm, res.records.gap_mm, atol=1e-3)
    agree = (res32.records.established == res.records.established).mean()
    assert agree > 0.99
    rows = res.records.to_dicts()
    assert len(rows) == 1000 and {"frame", "pad", "regions", "established", "gap_mm"} <= set(rows[0])


def test_penetration_matches_brute_force_on_coarse_mesh():
    """The early-terminated per-frame max of Eq. 18 equals the brute-force max."""
    from extreme_motion_retargeting.eval import penetration_per_frame

    cyl = trimesh.creation.cylinder(radius=0.03, height=0.1, sections=16)  # large triangles
    rng = np.random.default_rng(2)
    T, ns = 4, 800
    pts = rng.uniform(-0.05, 0.05, size=(T, ns, 3))
    poses = np.stack([np.eye(4)] * T)
    poses[:, :3, 3] = rng.normal(0, 0.01, size=(T, 3))
    pen = penetration_per_frame(pts, cyl, poses)
    for t in range(T):
        local = pts[t] - poses[t, :3, 3]
        inside = cyl.contains(local)
        d, _, _ = point_mesh_distance(local[inside], cyl.vertices, cyl.faces)
        assert pen[t] == pytest.approx(d.max() if inside.any() else 0.0, abs=1e-12)
    q = _MeshQuery(cyl.vertices, cyl.faces)
    ref, _, _ = point_mesh_distance(pts[0], cyl.vertices, cyl.faces)
    np.testing.assert_allclose(q.distance(pts[0]), ref, atol=1e-12)
    assert (q.upper_bound(pts[0]) >= ref - 1e-12).all()


def test_certified_paths_match_plain_on_mixed_triangle_sizes(monkeypatch):
    """Radius-grouped distance query and the frame-batched Eq. 18 maximum equal the plain full scan
    bit for bit on a mesh with a few large triangles among many small ones."""
    from extreme_motion_retargeting.eval import penetration_per_frame

    box = trimesh.creation.box(extents=(0.08, 0.05, 0.04))  # 12 large triangles
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.02)  # small triangles
    ball.apply_translation((0.03, 0.0, 0.0))
    mesh = trimesh.util.concatenate([box, ball])
    rng = np.random.default_rng(5)
    T, ns = 40, 300
    pts = rng.uniform(-0.06, 0.06, size=(T, ns, 3))
    poses = np.stack([np.eye(4)] * T)
    poses[:, :3, 3] = rng.normal(0, 0.005, size=(T, 3))
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    q = _MeshQuery(mesh.vertices, mesh.faces)
    d_plain, pen_plain = q.distance(pts[0]), penetration_per_frame(pts, mesh, poses)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    np.testing.assert_array_equal(q.distance(pts[0]), d_plain)
    np.testing.assert_array_equal(penetration_per_frame(pts, mesh, poses), pen_plain)
    assert (pen_plain > 0).sum() > T // 2


def test_lazy_penetration_orders_by_the_cached_grid_bound(monkeypatch):
    """The certified Eq. 18 maximum visits samples by the cached per-object grid bound (0.1.9's ordering; the exact
    per-sample bound it replaced cost ~2x the scoring time) and still equals the plain full scan, on an open mesh."""
    from extreme_motion_retargeting.eval import penetration_per_frame
    from extreme_motion_retargeting.geometry import certified

    monkeypatch.setenv("EMR_GEOMETRY_CACHE", "off")
    cup = trimesh.creation.cylinder(radius=0.03, height=0.08, sections=24)
    keep = cup.face_normals[:, 2] < 0.9  # drop the top cap: an open cup
    mesh = trimesh.Trimesh(cup.vertices, cup.faces[keep], process=False)
    rng = np.random.default_rng(7)
    T, ns = 12, 200
    pts = rng.uniform(-0.04, 0.04, size=(T, ns, 3))
    poses = np.stack([np.eye(4)] * T)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    pen_plain = penetration_per_frame(pts, mesh, poses)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    calls = []
    real = certified.upper_grid

    def spy(mesh, upper_fn, key_extra=""):
        calls.append(key_extra)
        return real(mesh, upper_fn, key_extra)

    monkeypatch.setattr(certified, "upper_grid", spy)
    np.testing.assert_array_equal(penetration_per_frame(pts, mesh, poses), pen_plain)
    assert calls == ["mesh_query_k1"]


def test_no_anchor_clip(hand):
    q = np.repeat(_q(hand), 3, axis=0)
    R = len(REGIONS)
    zeros3 = np.zeros((3, R, 3))
    anchors = ContactAnchors(list(REGIONS), zeros3, zeros3, np.zeros((3, R)), np.zeros((3, R), bool))
    res = evaluate_trajectory(hand, q, anchors)
    assert len(res.records) == 0 and not res.frame_has_anchor.any()
    s = res.summary()
    assert math.isnan(s["contact_rate"]) and math.isnan(s["gap_mm_median"])
    agg = aggregate([res])
    assert agg["n_anchor_frames"] == 0 and math.isnan(agg["gap_mm_clip_median_mean"])
    with pytest.raises(ValueError):
        evaluate_trajectory(hand, q[:2], anchors)


def test_tab1_mm_rows_reproduce_paper_combination():
    """Tab. 1 mm rows = Tab. 8 statistic; glove + mocap = anchor-frame weighted (1.54, 1.36 -> 1.38)."""

    def bed(n, gap, rate, n_clips=3):
        clips = []
        sizes = [n // n_clips] * (n_clips - 1) + [n - (n // n_clips) * (n_clips - 1)]
        n_est = round(rate * n)
        est = np.zeros(n, bool)
        est[:n_est] = True
        start = 0
        for k in sizes:
            e = est[start : start + k]
            start += k
            clips.append(
                ClipMetrics(
                    records=_records(e, e, e, np.full(k, gap)),
                    num_frames=k,
                    frame_has_anchor=np.ones(k, bool),
                    penetration_mm=None,
                )
            )
        return aggregate(clips)

    glove, mocap = bed(5464, 1.54, 0.891), bed(40254, 1.36, 0.761)
    assert glove["gap_mm_tab1"] == pytest.approx(1.54) and mocap["gap_mm_tab1"] == pytest.approx(1.36)
    both = combine_beds([glove, mocap])
    assert both["n_anchor_frames"] == 45718
    tab = format_table({"CARD": both})
    lines = tab.splitlines()
    assert lines[2] == "| Contact rate (%) ↑ | 77.7 |"
    assert lines[5] == "| Gap (mm) ↓ | 1.38 |"
    assert lines[6] == "| Penetration (mm) ↓ | – |"
    # A single bed prints the same mm value in the Tab. 1 and Tab. 8 layouts.
    tab1 = format_table({"CARD": glove}).splitlines()[5]
    tab8 = format_table({"CARD": glove}, protocol="by_source").splitlines()[5]
    assert tab1 == tab8 == "| Gap (mm) ↓ | 1.54 |"


def test_combined_bed_ablation_and_by_source_tables_have_values():
    a = ClipMetrics(
        records=_records([1, 0], [1, 0], [1, 0], [1.0, 3.0]),
        num_frames=2,
        frame_has_anchor=np.ones(2, bool),
        penetration_mm=np.array([2.0, 5.0]),
    )
    b = ClipMetrics(
        records=_records([1], [1], [1], [4.0]),
        num_frames=1,
        frame_has_anchor=np.ones(1, bool),
        penetration_mm=np.array([1.0]),
    )
    both = combine_beds([aggregate([a]), aggregate([b])])
    abl = format_table({"both": both}, protocol="ablation").splitlines()[2]
    # Gap = mean of per-clip medians (2.0, 4.0); Pen. = mean of per-clip maxima (5.0, 1.0).
    assert abl == "| both | 66.7 | 100.0 | 100.0 | 3.00 | 3.00 |"
    src = format_table({"both": both}, protocol="by_source").splitlines()
    assert src[5] == "| Gap (mm) ↓ | 3.00 |" and src[6] == "| Penetration (mm) ↓ | 2.25 |"
    # A key absent from a result prints "–" with a warning (None is a silent "–").
    with pytest.warns(UserWarning):
        format_table({"x": {"contact_rate": 0.5}})


def test_eq15_readings_for_inside_anchor_with_dorsal_nearest_sample(hand):
    """Eq. 15 readings: deep inside M_f with a flipped (dorsal) s* differs between them."""
    q = _q(hand)
    _, p, n, pal, _, _ = _pad_world(hand, q, "right_index_MP")
    idx = np.flatnonzero(pal)
    c = p[idx] - 0.004 * n[idx]  # 4 mm beneath the palmar surface
    q_all = np.repeat(q, len(idx), axis=0)
    anchors = _anchors(["index_middle"] * len(idx), c, n[idx])
    res = evaluate_trajectory(hand, q_all, anchors)
    r = res.records
    flipped = r.inside & ~r.nearest_sample_palmar
    assert flipped.sum() >= 5
    assert res.meta["eq15"] == "grouped"
    assert not r.established[flipped].any() and r.established_sentence[flipped].all()
    alt = evaluate_trajectory(hand, q_all, anchors, eq15="sentence")
    np.testing.assert_array_equal(alt.records.established, r.established_sentence)
    np.testing.assert_array_equal(alt.records.established_grouped, r.established)
    assert alt.summary()["contact_rate"] > res.summary()["contact_rate"]
    # In-cone follows the selected reading; RR too.
    assert (alt.records.in_cone <= alt.records.established).all()
    assert (alt.records.correct_region <= alt.records.established).all()
    with pytest.raises(ValueError):
        evaluate_trajectory(hand, q_all, anchors, eq15="nope")


def test_inside_test_handles_overlapping_watertight_shells(hand):
    from extreme_motion_retargeting.eval import penetration_per_frame
    from extreme_motion_retargeting.eval.metrics import _inside_mesh, _watertight_bodies

    # Two overlapping boxes as one watertight mesh with two bodies.
    b1 = trimesh.creation.box((0.04, 0.04, 0.04))
    b2 = trimesh.creation.box((0.04, 0.04, 0.04)).apply_translation((0.02, 0.0, 0.0))
    mesh = trimesh.util.concatenate([b1, b2])
    assert mesh.is_watertight and mesh.body_count == 2
    overlap = np.array([[0.01, 0.0, 0.0]])  # inside both boxes
    assert not mesh.contains(overlap)[0]  # ray parity fails here
    assert _inside_mesh(overlap, mesh, _watertight_bodies(mesh))[0]
    outside = np.array([[0.05, 0.0, 0.0], [-0.03, 0.0, 0.0]])
    assert not _inside_mesh(outside, mesh, _watertight_bodies(mesh)).any()
    # Eq. 18: the overlap point is 1 cm from the nearest (buried) face, +x of b1 / -x of b2,
    # but 2 cm below the surface of the union solid; the depth is measured to the union.
    pen = penetration_per_frame(overlap[None], mesh)
    assert pen[0] == pytest.approx(0.02, abs=1e-6)
    pts = np.array([[[0.01, 0.0, 0.0]], [[0.005, 0.0, 0.0]], [[-0.015, 0.0, 0.0]]])
    assert np.allclose(penetration_per_frame(pts, mesh), [0.02, 0.02, 0.005], atol=1e-6)
    # SHARPA right_pinky_MC: watertight with several overlapping shells.
    g = _eval_data(hand).links[hand.pad_index["right_pinky_MC"]]
    comp = g.components[0]
    assert comp.watertight and comp.bodies is not None and len(comp.bodies) > 1
    rng = np.random.default_rng(0)
    pts = rng.uniform(g.query.lower, g.query.upper, (20000, 3))
    count = sum(np.asarray(b.contains(pts), int) for b in comp.bodies)
    multi = pts[count >= 2]
    assert len(multi) > 0
    assert g.inside(multi).all()


def test_penetration_from_pseudo_object_field(hand):
    """Eq. 18 against the App. D pseudo-object (video bed of Tab. 6-7) equals the hull mesh."""
    from extreme_motion_retargeting.eval import penetration_from_field, penetration_per_frame
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import PseudoObject

    q = np.repeat(_q(hand), 2, axis=0)
    poses = hand.link_poses(torch.as_tensor(q, dtype=DT))
    apex = hand.apex_world(poses)[0, 1].numpy()
    # Wrist frames: frame 0 puts a 2 cm cube (hull) around the index apex, frame 1 far away.
    ang = 0.4
    R0 = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    rot = np.stack([R0, R0])
    org = np.stack([apex, apex + np.array([0.5, 0.0, 0.0])])
    corners = 0.01 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    po = PseudoObject(rot, org, corners)
    surf = hand.hand_surface_world(poses).numpy()
    pen = penetration_from_field(surf, po)
    wrist = np.stack([np.eye(4)] * 2)
    wrist[:, :3, :3], wrist[:, :3, 3] = rot, org
    ref = penetration_per_frame(surf, po.hull_mesh(), wrist)
    assert pen[0] > 0.002 and pen[1] == 0.0
    np.testing.assert_allclose(pen, ref, atol=1e-9)
    # Analytic depth inside the cube: 10 mm minus the largest |local coordinate|.
    local = (surf[0] - org[0]) @ R0
    analytic = max(0.0, (0.01 - np.abs(local).max(axis=1)).max())
    assert pen[0] == pytest.approx(analytic, abs=1e-9)
    anchors = _anchors(["index_distal", "index_distal"], np.stack([apex, apex]), np.zeros((2, 3)) + [0, 0, 1])
    res = evaluate_trajectory(hand, q, anchors, object_field=po)
    np.testing.assert_allclose(res.penetration_mm, 1e3 * pen, atol=1e-6)
    assert res.meta["penetration_source"] == "pseudo"
    agg = aggregate([res])
    assert agg["pen_mm_clip_max_mean"] == pytest.approx(1e3 * pen.max())
    with pytest.raises(ValueError):
        evaluate_trajectory(hand, q, anchors, object_field=po, object_mesh=po.hull_mesh())


def test_penetration_deep_inside_large_object_is_exact_and_fast(hand):
    """Eq. 18 with the whole hand deep inside a large, coarsely tessellated box."""
    import time

    from extreme_motion_retargeting.eval import penetration_per_frame

    T = 3
    poses = hand.link_poses(torch.zeros(T, hand.dof, dtype=DT))
    surf = hand.hand_surface_world(poses).numpy()
    centre = surf[0].mean(0)
    half = 0.25
    box = trimesh.creation.box((2 * half,) * 3).apply_translation(centre)
    start = time.perf_counter()
    pen = penetration_per_frame(surf, box)
    assert time.perf_counter() - start < 15.0
    analytic = (half - np.abs(surf - centre).max(axis=2)).max(axis=1)
    np.testing.assert_allclose(pen, analytic, atol=1e-12)
