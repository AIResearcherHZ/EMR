"""The two-hand solve's bookkeeping: DexterousPipeline.run_pair (polish variants, solve time) and the
job order, FPS frame count and summary labels of scripts/retarget/dexterous.py. Fake solves only."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.tasks.dexterous import bimanual
from extreme_motion_retargeting.tasks.dexterous import pipeline as pipeline_mod
from extreme_motion_retargeting.tasks.dexterous.pipeline import KEYPOINTS, DexterousPipeline

T = 6
SETTINGS = {
    "fast": SimpleNamespace(polish=True, init_source="geometric"),
    "surface": SimpleNamespace(polish=False, init_source="keypoints"),
}
ROUND0_S, ROUND_S, PRIOR_S = 2.0, 1.0, 1.5
CLIP = SimpleNamespace(num_frames=T)


def _script():
    spec = importlib.util.spec_from_file_location("emr_scripts_retarget_dexterous",
                                                  paths.REPO_ROOT / "scripts" / "retarget" / "dexterous.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakePipeline(DexterousPipeline):
    """run_clip with fixed solve times: each frax method adds the keypoint prior's time when it starts
    from it (as run_frax does), and a windowed re-solve of a polish variant raises (as the solver does)."""

    def __init__(self):
        self.task = SimpleNamespace(settings=lambda n: SETTINGS[n])
        self.robot = SimpleNamespace(capsule_radius=np.zeros(3))
        self.last_prior = None
        self.calls = []

    def run_clip(self, clip, names, obj=None, *, other_hand=None, other_hand_names=None, keep_state=False,
                 prior=None, resume=None, window=None, window_opts=None, **kw):
        self.calls.append(dict(names=list(names), resume=resume, window=window, keep_state=keep_state))
        first = resume is None and other_hand is not None and other_hand.get("margin_mm") == 0.0
        if prior is None and self.needs_keypoints(names):
            prior = SimpleNamespace(q=np.zeros((T, 3)), info={"timing": {"solve_s": PRIOR_S}})
        self.last_prior = prior
        runs = {}
        for n in names:
            if n == KEYPOINTS:
                runs[n] = SimpleNamespace(q=np.zeros((T, 3)), fps=0.0,
                                          info={"timing": {"solve_s": PRIOR_S}, "diagnostics": {}})
                continue
            st = SETTINGS[n]
            rs = None if resume is None else resume.get(n)
            if rs is not None and window is not None and st.polish:
                raise ValueError("a windowed re-solve needs the state ... without the polish pass")
            s = ROUND0_S if first else ROUND_S
            if st.init_source == "keypoints":
                s += prior.info["timing"]["solve_s"]
            runs[n] = SimpleNamespace(q=np.zeros((T, 3)), fps=0.0,
                                      info={"timing": {"solve_s": s}, "diagnostics": {}, "_state": object()})
        return runs


@pytest.fixture
def close_hands(monkeypatch):
    """The hands overlap on every frame, so every round runs."""
    monkeypatch.setattr(bimanual, "hand_gap_mm", lambda robot, a, b: np.full(len(a), -1.0))
    monkeypatch.setattr(pipeline_mod, "other_hand_capsules", lambda *a, **k: {})


def test_run_pair_polish_variant_runs_its_rounds_without_the_window(close_hands):
    pipe = FakePipeline()
    runs_r, runs_l, report = pipe.run_pair(CLIP, CLIP, ["fast"], None, None, rounds=2, pair=None, window=True)
    assert report["rounds_done"] == {"fast": 2}
    calls = [c for c in pipe.calls if c["names"] == ["fast"]]
    assert len(calls) == 2 + 4 and all(c["resume"] is None and c["window"] is None for c in calls)  # round 0 too
    rep = runs_r["fast"].info["diagnostics"]["pair_solve"]
    assert "window" not in rep and "window_rounds" not in rep
    assert runs_r["fast"].info["timing"]["solve_s"] == pytest.approx(ROUND0_S + 2 * ROUND_S)


def test_run_pair_window_kept_for_the_other_methods(close_hands):
    pipe = FakePipeline()
    runs_r, _, report = pipe.run_pair(CLIP, CLIP, ["fast", "surface"], None, None, rounds=1, pair=None,
                                      window=True)
    assert report["rounds_done"] == {"fast": 1, "surface": 1} and report["window"] is True
    surf = [c for c in pipe.calls if c["names"] == ["surface"]]
    assert all(c["resume"] is not None and c["window"] is not None for c in surf)
    assert "window_rounds" in runs_r["surface"].info["diagnostics"]["pair_solve"]
    assert "window" not in runs_r["fast"].info["diagnostics"]["pair_solve"]


@pytest.mark.parametrize("window", [False, True])
def test_run_pair_solve_time_subtracts_the_prior_only_where_it_was_added(close_hands, window):
    pipe = FakePipeline()
    runs_r, runs_l, _ = pipe.run_pair(CLIP, CLIP, ["fast", "surface", KEYPOINTS], None, None, rounds=2,
                                      pair=None, window=window)
    for runs in (runs_r, runs_l):
        # geometric start: round 0 and the rounds, no prior
        assert runs["fast"].info["timing"]["solve_s"] == pytest.approx(ROUND0_S + 2 * ROUND_S)
        # keypoint start: the prior's time once (round 0), the rounds without it
        assert runs["surface"].info["timing"]["solve_s"] == pytest.approx(ROUND0_S + PRIOR_S + 2 * ROUND_S)


def test_pair_job_order():
    order = _script().pair_job_order
    rl = [("a", "right"), ("a", "left"), ("b", "right"), ("b", "left")]
    assert order(rl) == rl  # --sides right left: unchanged
    assert order([("a", "left"), ("a", "right"), ("b", "left"), ("b", "right")]) == rl
    assert order([("b", "left"), ("a", "right")]) == [("b", "left"), ("a", "right")]  # one hand each
    assert order([("a", "right"), ("b", "right")]) == [("a", "right"), ("b", "right")]


def test_trajectory_frames_counts_a_two_hand_time_step_once():
    frames = _script().trajectory_frames
    assert frames([{"sequence": "a", "frames": 10}, {"sequence": "b", "frames": 7}]) == 17
    two = [{"sequence": "a", "frames": 10}, {"sequence": "a", "frames": 10}, {"sequence": "b", "frames": 7}]
    assert frames(two) == 17


def test_bimanual_summary_labels_only_paired_methods(tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "aggregate", lambda xs: {})
    monkeypatch.setattr(mod, "fmt", lambda v, kind: "-")
    monkeypatch.setattr(bimanual, "hand_gap_mm", lambda robot, a, b: np.full(len(a), 3.0))
    methods = ["contact_frax", "contact_surface"]
    for clip in ("a", "a_left"):
        np.savez(tmp_path / f"{clip}.npz", **{f"q_{m}": np.zeros((T, 3)) for m in methods})
    rows = [{"sequence": "a", "side": "right", "clip": "a"}, {"sequence": "a", "side": "left", "clip": "a_left"}]
    metrics = {m: [None, None] for m in methods}
    out = mod.bimanual_summary(None, tmp_path, rows, metrics, methods, 2, ["contact_surface"])
    gap = {m: next(line for line in out if line.startswith(mod.LABELS[m] + ":")) for m in methods}
    assert "solved independently" in gap["contact_frax"]
    assert "two-hand solve, 2 rounds" in gap["contact_surface"]
    out = mod.bimanual_summary(None, tmp_path, rows, metrics, methods, 2)  # default: every method paired
    assert sum("two-hand solve, 2 rounds" in line for line in out) == 2
