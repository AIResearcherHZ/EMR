"""extreme_motion_retargeting.tasks.dexterous: the Eq. 1 objective solved with frax.

FK and objective parity with the torch model (robots.RobotHand, tasks.dexterous.costs), the
analytic Jacobian against JAX's jvp, the feasible box, and a short synthetic episode end to end.
All on the CPU in float64.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from extreme_motion_retargeting.eval.bench import cut_clip, evaluate_clip, make_clip
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig, frax_settings
from extreme_motion_retargeting.tasks.dexterous.costs import FrameTargets, evaluate_costs
from extreme_motion_retargeting.robots import RobotHand

from extreme_motion_retargeting.tasks.dexterous import model as M  # configures JAX before it is imported
from extreme_motion_retargeting.tasks.dexterous import solver as FS

import jax
import jax.numpy as jnp


@pytest.fixture(scope="module")
def robot64() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float64)


@pytest.fixture(scope="module")
def frax(robot64):
    return FS.FraxRetargeter(robot64, SolverConfig())


@pytest.fixture(scope="module")
def clip():
    """A 16-frame window of the tripod pinch (glove-like contact) with anchors on most frames."""
    full = make_clip("tripod_sphere", 0, "pressure")
    ep, anchors = cut_clip(full.episode, full.anchors, slice(24, 40))
    return type(full)(full.preset, full.seed, full.mode, ep, anchors)


@pytest.fixture(scope="module")
def data(frax, clip):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        return frax.frame_data(clip.hand, clip.anchors)


def random_poses(robot, q_ref: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Poses around ``q_ref`` (wrist +-1 cm / 0.2 rad, joints uniform within the limits)."""
    rng = np.random.default_rng(seed)
    lo, hi = robot.q_lower.double().numpy(), robot.q_upper.double().numpy()
    q = np.repeat(q_ref[None], n, 0)
    q[:, :3] += rng.uniform(-0.01, 0.01, (n, 3))
    q[:, 3:6] += rng.uniform(-0.2, 0.2, (n, 3))
    q[:, 6:] = rng.uniform(lo, hi, (n, len(lo)))
    return q


def card_targets(robot, cfg, frax, data, t, q_prev, prev_s, prev_active):
    pads = data["pads"]
    hand_terms = data["fr"]
    return FrameTargets.build(
        robot,
        cfg,
        c=pads["c"][t],
        d=pads["d"][t],
        force=pads["force"][t],
        active=pads["active"][t],
        u=pads["u"][t],
        prev_s_local=prev_s,
        prev_active=prev_active,
        apex_h=hand_terms["apex_h"][t],
        normal_h=hand_terms["normal_h"][t],
        axis_h=hand_terms["axis_h"][t],
        q_prev=q_prev,
        object_fn=data["object_sdf"].for_frame(t),
        w_obj=data["w_obj"],
    )


def jax_ref(frax, data, t, q_prev, prev_s, prev_active):
    fr = {k: jnp.asarray(v[t]) for k, v in data["fr"].items() if k in FS.REF_KEYS}
    has_prev = 0.0 if q_prev is None else 1.0
    qp = jnp.zeros(6 + frax.model.n_joints) if q_prev is None else jnp.asarray(q_prev)
    return FS.frame_ref(
        fr,
        qp,
        jnp.asarray(np.nan_to_num(prev_s)),
        jnp.asarray(prev_active, float),
        jnp.asarray(has_prev),
        frax.model,
        data["cfg"],
    )


def test_fk_parity(robot64, frax, data):
    q = random_poses(robot64, data["fr"]["q_init"][5], 16)
    with torch.no_grad():
        ref = robot64.link_poses(torch.as_tensor(q)).numpy()
    ours = np.stack([np.asarray(jax.jit(frax.model.poses_card)(jnp.asarray(qi))) for qi in q])
    assert np.abs(ours - ref).max() < 1e-9


def perturbed_init(robot, q_init: np.ndarray, seed: int = 2) -> np.ndarray:
    """A smooth trajectory near ``q^init`` but off the frax solver's own fixed points: the
    initializer's poses plus noise (wrist +-2 mm / 0.05 rad, joints +-0.1 rad within the limits)."""
    rng = np.random.default_rng(seed)
    lo, hi = robot.q_lower.double().numpy(), robot.q_upper.double().numpy()
    q = np.array(q_init, np.float64, copy=True)
    q[:, :3] += rng.uniform(-0.002, 0.002, q[:, :3].shape)
    q[:, 3:6] += rng.uniform(-0.05, 0.05, q[:, 3:6].shape)
    q[:, 6:] = np.clip(q[:, 6:] + rng.uniform(-0.1, 0.1, q[:, 6:].shape), lo, hi)
    return q


@pytest.mark.parametrize("kind", ["random", "perturbed_init", "solved"])
def test_objective_parity(robot64, frax, data, clip, kind):
    """Every Eq. 1 term, the penetration depth and the palm gap match ``evaluate_costs``, on random
    poses, on a perturbed q^init trajectory (not produced by the frax solver) and on the frax
    solver's per-frame trajectory, each with its sequential state."""
    cfg = SolverConfig()
    F = len(robot64.pad_links)
    T = len(data["fr"]["q_init"])
    if kind == "solved":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*thumb map.*")
            q_all = frax.retarget(clip.hand, clip.anchors).q_raw
    elif kind == "perturbed_init":
        q_all = perturbed_init(robot64, data["fr"]["q_init"])
    else:
        q_all = random_poses(robot64, data["fr"]["q_init"][T // 2], T, seed=1)
    cost = jax.jit(lambda q, ref: M.card_cost(frax.model, q, ref, data["cfg"]))
    q_prev, prev_s, prev_active = None, np.full((F, 3), np.nan), np.zeros(F, bool)
    worst = {}
    for t in range(T):
        q = q_all[t]
        tg = card_targets(robot64, cfg, frax, data, t, q_prev, prev_s, prev_active)
        with torch.no_grad():
            ct = evaluate_costs(robot64, torch.as_tensor(q[None]), tg, cfg)
        jt = cost(jnp.asarray(q), jax_ref(frax, data, t, q_prev, prev_s, prev_active))
        for k in (
            "reach",
            "cone",
            "anti_slip",
            "style_tip",
            "style_normal",
            "style_bone",
            "smooth",
            "collision_self",
            "collision_obj",
            "total",
            "max_penetration_mm",
        ):
            a, b = float(getattr(ct, k)[0]), float(jt[k])
            worst[k] = max(worst.get(k, 0.0), abs(a - b) / max(1.0, abs(a)))
        # Palm-finger gap: exact below 8 mm (CARD's coarse capsule bound refined on the samples);
        # above, the coarse lower bound is kept (both clear the 6 mm test).
        a, b = float(ct.min_palm_gap_mm[0]), float(jt["palm_gap_lb_mm"])
        if min(a, b) < 8.0:
            worst["palm_gap"] = max(worst.get("palm_gap", 0.0), abs(a - b))
        assert (a >= cfg.m_mm) == (b >= cfg.m_mm)
        idx = tg.pads.numpy()
        new_s = np.full((F, 3), np.nan)
        new_s[idx] = ct.s_star_local[0].numpy()
        q_prev, prev_s, prev_active = q, new_s, data["pads"]["active"][t].copy()
    assert max(worst.values()) < 1e-6, worst


def test_jacobian_matches_jvp(frax, data):
    """Analytic rows Jacobian vs ``jax.linearize`` of the same rows (selection held fixed)."""
    fm, model, cfg = frax.fm, frax.model, {**data["cfg"], "w_orient": 50.0}  # orientation rows on too
    st = frax.settings
    step, _ = FS.make_engine(fm, cfg, st)
    ev = jax.jit(step.evaluate)
    q_init = data["fr"]["q_init"]
    F = model.n_pad
    worst = 0.0
    for t in (3, 8, 12):
        ref = jax_ref(frax, data, t, q_init[t - 1], np.zeros((F, 3)), data["pads"]["active"][t - 1])
        ref.update(
            prior_q=jnp.asarray(q_init[t - 1]),
            prior_wt=jnp.asarray(20.0),
            prior_wr=jnp.asarray(5.0),
            prior_wj=jnp.asarray(0.5),
            orient_g=jnp.linspace(0.2, 1.0, model.n_pad),
        )
        x = M.card_to_x(jnp.asarray(q_init[t] + 0.003))
        _, _, sel = ev(x, ref)

        def rows(x, ref=ref, sel=sel):
            a, b, c = M.merged_rows(model, x, ref, cfg, sel, st.margin_mm)
            return jnp.concatenate([a, b, c])

        E = model.robot.velocity_to_qdot_map(x)
        _, jvp = jax.linearize(rows, x)
        J_ref = np.asarray(jax.vmap(jvp, out_axes=1)(E.T))
        jac = jax.jit(lambda x, ref=ref, sel=sel: fm.jacobian(x, ref, cfg, sel, st.margin_mm))
        J = np.asarray(jnp.concatenate(jac(x)))
        worst = max(worst, np.abs(J - J_ref).max() / max(1.0, np.abs(J_ref).max()))
    assert worst < 1e-8


def test_episode_box_and_result(robot64, clip):
    """Short synthetic episode: a RetargetResult with every per-frame pose inside the feasible box
    (joint limits, velocity caps around the previous solution), all frames pass the hard tests, and
    the merit's objective equals the Eq. 1 term breakdown."""
    cfg = SolverConfig()
    fx = FS.FraxRetargeter(robot64, cfg, variant="fast")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        res = fx.retarget(clip.hand, clip.anchors)
    T = clip.num_frames
    assert res.q.shape == res.q_raw.shape == (T, robot64.dof)
    assert np.isfinite(res.q).all() and len(res.cost_log) == T
    lo, hi = robot64.q_lower.numpy(), robot64.q_upper.numpy()
    q = res.q_raw
    assert (q[:, 6:] >= lo - 1e-9).all() and (q[:, 6:] <= hi + 1e-9).all()
    step = np.abs(np.diff(q, axis=0))
    assert step[:, :3].max() <= cfg.vel_cap_t_m + 1e-9
    assert step[:, 6:].max() <= cfg.vel_cap_theta_rad + 1e-9
    assert res.diagnostics["feasible_frames"] == 1.0
    assert res.diagnostics["merit_vs_card_total_maxrel"] < 1e-6
    for k in ("init_s", "setup_s", "solve_s", "fps", "filter_s", "total_s", "compile_s"):
        assert k in res.timing
    act = res.active_pads
    assert np.isnan(res.s_star_local[~act]).all() and np.isfinite(res.s_star_local[act]).all()


def test_polish_pass_stays_in_its_box(robot64, clip):
    """The polish pass re-solves every frame inside its box around the filtered trajectory (joint
    limits kept) and its time is part of the solve time."""
    from dataclasses import replace

    cfg = SolverConfig()
    st = replace(FS.frax_settings("fast"), polish=True, polish_sg_window=0)  # no final filter: the box is exact
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        plain = FS.FraxRetargeter(robot64, cfg, settings=replace(st, polish=False)).retarget(clip.hand, clip.anchors)
        pol = FS.FraxRetargeter(robot64, cfg, settings=st).retarget(clip.hand, clip.anchors)
    np.testing.assert_allclose(pol.q_raw, plain.q_raw)
    d = np.abs(pol.q - plain.q)
    assert d[:, :3].max() <= st.polish_t_m + 1e-9
    assert d[:, 6:].max() <= st.polish_joint_rad + 1e-9
    lo, hi = robot64.q_lower.numpy(), robot64.q_upper.numpy()
    assert (pol.q[:, 6:] >= lo - 1e-9).all() and (pol.q[:, 6:] <= hi + 1e-9).all()
    assert pol.timing["polish_s"] > 0 and pol.timing["solve_s"] >= pol.timing["polish_s"]


PRIOR_FIRST_HANDS = (
    "sharpa_wave",
    "unitree_dex5",
    "wuji_hand2",
    "rp_hand",
    "linker_hand_l20",
    "linker_hand_o6",
    "brainco_revo2",
)


def test_prior_first_is_on_in_the_surface_preset_only():
    """The Hand mesh + Object mesh mode ("surface") puts the priors on the first frame, in the Python preset and
    in every hand's task config; "fast" and "surface_strict" keep the former first frame. Setting it off (the
    CLI's ``--frax-set prior_first=0``) gives the former first frame back, everything else unchanged."""
    from dataclasses import replace

    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

    assert not FS.FraxSettings().prior_first
    assert FS.frax_settings("surface").prior_first
    assert not FS.frax_settings("fast").prior_first and not FS.frax_settings("surface_strict").prior_first
    for hand in PRIOR_FIRST_HANDS:
        task = load_task_config(params.task_config_path("dexterous", "mano", hand))
        assert {name: st.prior_first for name, st in task.frax.items()} == {
            "fast": False,
            "surface": True,
            "surface_strict": False,
        }, hand
    off = replace(FS.frax_settings("surface"), prior_first=False)
    assert replace(off, prior_first=True) == FS.frax_settings("surface")


def test_prior_first_keeps_the_first_frame_on_its_prior(robot64, clip):
    """``prior_first`` adds the wrist / joint priors to the first frame: without them (the former behaviour,
    still the default of "fast") the first raw wrist lands ~12 deg / ~22 mm from q_init on this clip, with them
    within a degree and a few mm (the fingers may still give way to the contact terms, so only their RMS offset
    is checked)."""
    from dataclasses import replace

    from scipy.spatial.transform import Rotation

    st = FS.frax_settings("fast")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        off = FS.FraxRetargeter(robot64, SolverConfig(), settings=st).retarget(clip.hand, clip.anchors)
        on = FS.FraxRetargeter(robot64, SolverConfig(), settings=replace(st, prior_first=True)).retarget(
            clip.hand, clip.anchors
        )
    np.testing.assert_allclose(on.q_init, off.q_init)

    def offset(r):
        """First frame's wrist rotation (deg), translation (mm) and joint RMS (rad) from q_init."""
        q, qi = r.q_raw[0], r.q_init[0]
        rot = np.degrees((Rotation.from_rotvec(q[3:6]).inv() * Rotation.from_rotvec(qi[3:6])).magnitude())
        return rot, 1e3 * np.linalg.norm(q[:3] - qi[:3]), np.sqrt(np.mean((q[6:] - qi[6:]) ** 2))

    (rot_on, t_on, j_on), (rot_off, t_off, j_off) = offset(on), offset(off)
    assert rot_off > 5.0 and rot_on < 1.0, (rot_off, rot_on)
    assert t_on < 5.0 and t_on < t_off and j_on <= j_off, (t_on, t_off, j_on, j_off)
    assert on.diagnostics["feasible_frames"] == 1.0


def test_free_weight_ramps_away_from_contact():
    active = np.zeros((12, 3), bool)
    active[5:7, 1] = True
    w = FS.free_weight(active, 4)
    np.testing.assert_allclose(w, [1, 1, 0.75, 0.5, 0.25, 0, 0, 0.25, 0.5, 0.75, 1, 1])
    np.testing.assert_allclose(FS.free_weight(np.zeros((3, 2), bool), 4), [1, 1, 1])


def test_speedups_keep_the_trajectory(robot64, frax, clip):
    """The exact speedups of ``fast`` (cluster-count buckets, tighter hull-plane padding, the lazy merit,
    the clustered Eq. 2 search) solve to the same trajectory as ``fast`` without them, with the same
    iterations."""
    from dataclasses import replace

    plain = replace(frax_settings("fast"), cull_min=0, plane_buckets=False, lazy_merit=False, pad_clusters=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        ref = FS.FraxRetargeter(robot64, SolverConfig(), variant="fast", settings=plain).retarget(
            clip.hand, clip.anchors
        )
        res = FS.FraxRetargeter(robot64, SolverConfig(), variant="fast").retarget(clip.hand, clip.anchors)
    assert np.abs(res.q_raw - ref.q_raw).max() < 1e-9
    assert res.diagnostics["iterations_mean"] == ref.diagnostics["iterations_mean"]


def test_plane_bucket():
    assert [FS.plane_bucket(n) for n in (1, 16, 17, 24, 25, 33, 49, 65, 97, 129)] == [
        16,
        16,
        24,
        24,
        32,
        48,
        64,
        96,
        128,
        192,
    ]


def test_compiled_sets_are_bounded(frax, data):
    """At most ``MAX_COMPILED`` compiled sets per retargeter (each maps ~10k memory regions)."""
    for H in range(FS.MAX_COMPILED + 2):
        frax.compiled(data["cfg"], 1000 + H)  # builds (traces lazily); never run
        assert len(frax._compiled) <= FS.MAX_COMPILED


def test_program_budget_is_shared_by_the_process(monkeypatch):
    """The compiled-program budget counts the whole process: before a new compile it drops the least recently
    used sets of every registered cache (not only the compiling one) until the process's mappings plus the
    largest compile seen plus the spare fit in vm.max_map_count; each cache keeps its own count cap."""
    from extreme_motion_retargeting.solvers import jax_setup as JS

    budget = JS.ProgramBudget()
    monkeypatch.setattr(JS, "PROGRAMS", budget)
    a, b = JS.CompiledCache(8), JS.CompiledCache(2)
    maps = {"n": 1_000}
    monkeypatch.setattr(JS, "map_count", lambda: maps["n"])
    monkeypatch.setattr(JS, "map_limit", lambda: 65_530)
    monkeypatch.setattr(JS, "MAP_SPARE", 5_000)
    monkeypatch.setattr(budget, "largest", 15_000)
    for cache, key in ((a, "a1"), (b, "b1"), (a, "a2"), (b, "b2")):  # 14k mappings per compile
        assert cache.make_room() == 0
        cache[key] = key
        maps["n"] += 14_000
    assert budget.largest == 15_000 and maps["n"] == 57_000
    a.lookup("a1")  # a1 used again: b1 is now the oldest set of the process
    dropped = {"n": 0}

    def drop(cache, key, orig=JS.CompiledCache.drop):
        orig(cache, key)
        maps["n"] -= 14_000  # dropping a set unmaps its code
        dropped["n"] += 1

    monkeypatch.setattr(JS.CompiledCache, "drop", drop)
    assert a.make_room() == 1  # 57k + 15k + 5k > 65.5k: the process's oldest set goes (b1, another cache's)
    assert set(a) == {"a1", "a2"} and set(b) == {"b2"} and maps["n"] == 43_000
    a["a3"] = "a3"
    maps["n"] += 14_000
    assert b.make_room() == 1 and set(a) == {"a1", "a3"} and set(b) == {"b2"}  # a2 was the oldest
    b["b3"] = "b3"
    maps["n"] += 14_000
    n = b.make_room()  # b's own cap (2) drops b2 first; then a1, the oldest left, for the map budget
    assert "b2" not in b and n >= 1 and maps["n"] + 15_000 + 5_000 <= 65_530
    # without a map count (not Linux): at most two sets per cache
    monkeypatch.setattr(JS, "map_count", lambda: None)
    for k in ("x", "y", "z"):
        a.make_room()
        a[k] = k
    assert len(a) == 2


def test_program_budget_last_resort_clears_jax_caches(monkeypatch):
    """When dropping every kept set still leaves too little room (the mappings are held outside the caches),
    the budget clears JAX's caches once and then lets the compile go ahead."""
    import jax

    from extreme_motion_retargeting.solvers import jax_setup as JS

    budget = JS.ProgramBudget()
    monkeypatch.setattr(JS, "PROGRAMS", budget)
    a = JS.CompiledCache(8)
    a["a1"] = "a1"
    maps = {"n": 60_000}  # held outside the caches: dropping a1 frees nothing
    monkeypatch.setattr(JS, "map_count", lambda: maps["n"])
    monkeypatch.setattr(JS, "map_limit", lambda: 65_530)
    clears = {"n": 0}

    def clear():
        clears["n"] += 1
        maps["n"] = 20_000

    monkeypatch.setattr(jax, "clear_caches", clear)
    assert a.make_room() == 1 and len(a) == 0 and clears["n"] == 1 and budget.cleared == 1
    maps["n"] = 64_000  # nothing frees it: one clear per call, then the compile goes ahead
    monkeypatch.setattr(jax, "clear_caches", lambda: clears.__setitem__("n", clears["n"] + 1))
    assert a.make_room() == 0 and clears["n"] == 2
    assert "peak 64000 of 65530" in budget.summary()


def test_float32_robot_and_metrics(clip):
    """The benches' float32 robot works (the solver rebuilds a float64 model) and CARD's App. G
    metrics grade the result."""
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        res = FS.FraxRetargeter(robot, SolverConfig()).retarget(clip.hand, clip.anchors)
    assert res.q.shape == (clip.num_frames, robot.dof) and res.fps > 0
    assert evaluate_clip(robot, res.q, clip).summary()["contact_rate"] is not None


def test_orient_gate_follows_the_human_contact_side(robot64, clip):
    """1 where the push direction is the region's palmar normal, 0 where it is lateral, 0 off contact."""
    from dataclasses import replace as dc_replace

    from extreme_motion_retargeting.contact.anchors import region_charts

    rot, _ = region_charts(clip.hand)
    A = clip.anchors
    pad_d = dc_replace(A, d=np.where(A.active[..., None], rot[..., 2], 0.0))  # pressing with the pad
    side_d = dc_replace(A, d=np.where(A.active[..., None], rot[..., 1], 0.0))  # pushing sideways (chart y)
    g_pad = FS.orient_gate(clip.hand, pad_d, robot64, 0.5, 0.8)
    g_side = FS.orient_gate(clip.hand, side_d, robot64, 0.5, 0.8)
    names = list(A.region_names)
    on = np.zeros_like(g_pad, bool)
    for f, regs in robot64.pad_regions.items():
        idx = [names.index(r) for r in regs if r in names]
        if idx:
            on[:, f] = A.active[:, idx].any(1)
    assert on.any()
    np.testing.assert_allclose(g_pad[on], 1.0)
    np.testing.assert_allclose(g_side[on], 0.0, atol=1e-9)
    assert (g_pad[~on] == 0).all()


def test_windowed_resolve_resumes_the_state(robot64, clip):
    """``retarget(resume=..., window=...)`` (the two-hand rounds' windowed re-solve): a window of the whole clip
    is the full solve, an empty window keeps the resumed solve, and a window in the middle resumed from the
    same solve's state at the frame before it solves the same frames again (bit for bit)."""
    from dataclasses import replace

    st = replace(frax_settings("fast"), polish=False)
    fx = FS.FraxRetargeter(robot64, SolverConfig(), variant="fast", settings=st)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        base = fx.retarget(clip.hand, clip.anchors, keep_state=True)
        T = len(base.q)
        runs = {}
        for name, win in (
            ("all", np.ones(T, bool)),
            ("none", np.zeros(T, bool)),
            ("mid", np.isin(np.arange(T), [6, 7])),
        ):
            runs[name] = fx.retarget(
                clip.hand,
                clip.anchors,
                resume=base.state,
                window=win,
                window_opts={"tol_t_m": 0.0, "tol_rad": 0.0, "tol_joint_rad": 0.0, "blend": 0},
            )
    assert base.state is not None and runs["all"].state is None
    for name in ("all", "none", "mid"):
        assert np.array_equal(runs[name].q_raw, base.q_raw), name
        assert np.array_equal(runs[name].q, base.q), name
    assert runs["all"].timing["window"]["frames_solved"] == T
    assert runs["none"].timing["window"]["frames_solved"] == 0
    w = runs["mid"].timing["window"]  # resumed at frame 6: one compiled call of up to 16 frames covers the rest
    assert w["segments"] == 1 and w["frames_solved"] == T - 6
