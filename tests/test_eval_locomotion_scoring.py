"""Scoring any method's locomotion output: the shared result format read by scripts/eval/locomotion.py,
on synthetic data only (a standing G1 against a synthetic SOMA T-pose; no licensed data)."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.eval.formats import RetargetResult
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult, load_any

FPS = 30.0
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
G1_XML = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.xml"


def _load_script(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shared_format_and_emr_results_convert_both_ways(tmp_path):
    names = ["a_joint", "b_joint", "c_joint"]
    q = np.zeros((6, 10))
    q[:, 2], q[:, 3] = 0.8, 1.0
    q[:, 7:] = np.arange(18).reshape(6, 3) * 0.01
    shared = RetargetResult("gmr", "unitree_g1", FPS, q, names, "datasets/locomotion/set/clip.npz", reference_start=4,
                            meta={"solve_s": 0.5, "fixed_joints": ["c_joint"], "note": "x"})
    r = load_any(shared.save(tmp_path / "shared.npz"))
    assert (r.robot, r.fps, r.joint_names, r.num_frames, r.root_link) == ("unitree_g1", FPS, names, 6, "pelvis")
    np.testing.assert_array_equal(r.q, q)
    assert r.meta["human_meta"] == {"format": "auto", "source": "datasets/locomotion/set/clip.npz",
                                    "source_root": "data", "ground": "data", "frames": [4, 10, 1]}
    assert r.timing == {"solve_s": 0.5} and r.meta["dof"] == 2 and r.meta["method"] == "gmr" and r.meta["note"] == "x"
    back = r.to_retarget_result("gmr")
    assert (back.reference, back.reference_start, back.meta["solve_s"]) == ("datasets/locomotion/set/clip.npz", 4, 0.5)
    emr = LocomotionResult("unitree_g1", FPS, q, names, meta={"human_meta": {"source": "s/c.npz", "frames": [0, 6, 1]}})
    assert load_any(emr.save(tmp_path / "emr.npz")).meta["human_meta"]["source"] == "s/c.npz"  # EMR files as well


@pytest.mark.skipif(not HAS_MUJOCO or not G1_XML.is_file(), reason="needs the 'eval' extra and the G1 assets")
def test_evaluator_scores_a_shared_format_result(tmp_path, monkeypatch):
    from extreme_motion_retargeting.eval import locomotion as M
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.human.soma import SOMA_JOINT_NAMES

    soma_tests = _load_script("tests/test_human_soma.py", "emr_tests_soma")
    evaluator = _load_script("scripts/eval/locomotion.py", "emr_scripts_eval_locomotion")
    data = tmp_path / "data"
    (data / "set").mkdir(parents=True)
    t = 20
    soma_tests._write_soma(data / "set" / "clip.npz", np.zeros((t, len(SOMA_JOINT_NAMES), 3)),
                           np.zeros((t, 3)) + [0.0, 0.4, 0.0], soma_tests._rest_skeleton())
    monkeypatch.setattr(paths, "DATA_DIR", data)
    g1 = MjRobotModel("unitree_g1")
    n = len(g1.joint_names)
    tr = g1.run(np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0, 0.0]]), np.zeros((1, n)), contacts=False)
    sole = float(M.foot_lowest(tr.foot_points, tr.foot_radius)[0].min()) - 1.0
    q = np.zeros((t, 7 + n))
    q[:, 0], q[:, 2], q[:, 3] = np.linspace(0.0, 0.1, t), -sole, 1.0  # standing on the floor, walking 10 cm
    run = tmp_path / "runs" / "standing"
    RetargetResult("standing", "unitree_g1", FPS, q, list(g1.joint_names), "set/clip.npz",
                   meta={"solve_s": 0.01}).save(run / "clip.npz")
    out = tmp_path / "eval"
    assert evaluator.main(["--run", f"standing={run}", "--out", str(out)]) == 0
    report = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    (row,) = report["rows"]
    assert row["clip"] == "clip" and row["n_frames"] == t and row["robot"] == "unitree_g1"
    for k in ("lit_mpjpe_m", "limb_err_mean_deg", "foot_pen_max_m", "float_frac", "jjerk_rms", "lit_jump_frames"):
        assert np.isfinite(row[k]), k
    assert row["foot_pen_max_m"] < 1e-6 and row["lit_jump_frames"] == 0
    assert report["runs"]["standing"]["timing"]["solve_fps"] == pytest.approx(t / 0.01)
    assert "solve fps" in (out / "eval.md").read_text(encoding="utf-8")
