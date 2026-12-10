"""Two-stage HOI (``two_stage``, alias ``arch_b``): registry, settings, the pipeline's pure helpers, the wrist-bound
diagnostic of scripts/tools/profile_hoi.py (with the G1 and SHARPA Wave assets), and with GRAB and its convex parts
(``EMR_GRAB_PARTS_DIR``) a short G1 and H2 clip end to end."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import paths
from emr.paths import ASSETS_DIR, DATA_DIR

GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"
NEEDS_G1_SHARPA = pytest.mark.skipif(
    not (ASSETS_DIR / "robots" / "unitree_g1" / "g1_29dof_rev_1_0.xml").is_file()
    or not (ASSETS_DIR / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf").is_file(),
    reason="fetch the G1 and SHARPA Wave assets (scripts/setup/fetch_assets.py)",
)


def _parts_dir(var: str) -> Path | None:
    value = os.environ.get(var)
    return Path(value) if value and Path(value).is_dir() else None


GRAB_PARTS = _parts_dir("EMR_GRAB_PARTS_DIR")


def _harness():
    spec = importlib.util.spec_from_file_location(
        "profile_hoi", paths.REPO_ROOT / "scripts" / "tools" / "profile_hoi.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry():
    from emr.tasks import hoi
    from emr.tasks.hoi import pipeline_b, two_stage
    from emr.tasks.hoi.two_stage import TwoStagePipeline

    assert hoi.get_method("two_stage") is TwoStagePipeline and TwoStagePipeline.name == "two_stage"
    assert hoi.get_method("arch_b") is TwoStagePipeline  # compatibility alias
    # the names up to 0.1.8: the module path is the same module, the class name the same class
    assert pipeline_b is two_stage and pipeline_b.ArchBPipeline is TwoStagePipeline
    assert hoi.get_method("hand_first").__name__ == "HOIPipeline"
    rt = hoi.HOIRetargeter("unitree_h2_sharpa_wave", method="two_stage", config={"refit": False})
    assert rt.method.robot == "unitree_h2_sharpa_wave" and rt.method.config["refit"] is False


def test_settings_round_trip():
    from emr.tasks.hoi.body_solver import settings
    from emr.tasks.hoi.config import (
        ARCH_B_DEFAULTS,
        ARCH_B_TO_HAND_FIRST,
        DEFAULTS,
        TWO_STAGE_DEFAULTS,
        TWO_STAGE_TO_HAND_FIRST,
        ArchBConfig,
        HOIConfig,
        TwoStageConfig,
    )

    # the names up to 0.1.8 are aliases, also where they were importable from before (pipeline_b, body_solver)
    from emr.tasks.hoi import body_solver, pipeline_b

    assert ArchBConfig is TwoStageConfig and ARCH_B_DEFAULTS is TWO_STAGE_DEFAULTS
    assert ARCH_B_TO_HAND_FIRST is TWO_STAGE_TO_HAND_FIRST
    assert pipeline_b.ArchBConfig is TwoStageConfig and body_solver.ARCH_B_DEFAULTS is TWO_STAGE_DEFAULTS
    assert body_solver.ARCH_B_TO_HAND_FIRST is TWO_STAGE_TO_HAND_FIRST
    assert len(DEFAULTS) > len(TWO_STAGE_DEFAULTS) and HOIConfig().to_dict() == DEFAULTS
    assert 45 <= len(TWO_STAGE_DEFAULTS) <= 60 and TwoStageConfig().to_dict() == TWO_STAGE_DEFAULTS
    cfg = TwoStageConfig.from_dict({"refine_iters": 2, "refit_mm": 4.0}, robot="unitree_h2_dex5")
    assert (cfg.hand, cfg.body_config) == ("unitree_dex5", "smplx_to_unitree_h2")
    assert TwoStageConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    assert TwoStageConfig.from_dict(None, robot="unitree_g1_sharpa_wave").hand == "sharpa_wave"
    with pytest.raises(KeyError, match="smooth_iters"):
        TwoStageConfig.from_dict({"smooth_iters": 2})
    with pytest.raises(ValueError, match="hand"):
        TwoStageConfig.from_dict({"hand": "unitree_dex5"}, robot="unitree_g1_sharpa_wave")
    st = settings("unitree_h2_dex5", cfg.to_dict())
    assert all(st[v] == getattr(cfg, k) for k, v in TWO_STAGE_TO_HAND_FIRST.items())
    assert st["smooth_iters"] == 2 and st["steps_per_frame"] == cfg.sweep_steps and st["hand"] == "unitree_dex5"
    assert st["forearm_weight"] == 18.0 and settings("unitree_g1_dex5", cfg.to_dict())["forearm_weight"] == 0.0
    assert settings("unitree_h2_dex5", {**cfg.to_dict(), "forearm_weight": 2.0})["forearm_weight"] == 2.0


def test_acceleration_cap_rows_match_the_dense_rows():
    """The refine's acceleration-cap rows on the active (frame, column) entries: their band is the lower band of the
    dense ``sum w (d d^T)`` (``d`` the second-difference row of one column) and their gradient term is
    ``-sum w (a - target) d``; with no entry active the band is returned as it is."""
    import scipy.sparse as sp

    from emr.tasks.hoi.body_solver import _Band, _cap_rows

    rng = np.random.default_rng(3)
    T, n = 9, 8
    band = _Band(T, n)
    D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T))
    cols = np.array([0, 1, 2, 6, 7])
    on = rng.random((T - 2, len(cols))) < 0.4
    ac = rng.normal(size=(T - 2, len(cols)))
    tgt, w2 = 0.3 * np.sign(ac), rng.uniform(1.0, 2.0, len(cols))
    static = rng.normal(size=(band.u + 1, T * n))
    ab, g = _cap_rows(band, static, D, cols, on, ac, tgt, w2)
    H, gd, Dd = np.zeros((T * n, T * n)), np.zeros(T * n), D.toarray()
    for t, j in zip(*np.nonzero(on), strict=True):
        row = np.zeros(T * n)
        row[np.arange(T) * n + cols[j]] = Dd[t]
        H += w2[j] * np.outer(row, row)
        gd -= w2[j] * (ac[t, j] - tgt[t, j]) * row
    lower = np.zeros_like(H)
    for d in range(band.u + 1):
        lower[np.arange(d, T * n), np.arange(T * n - d)] = (ab - static)[d, : T * n - d]
    np.testing.assert_allclose(lower, np.tril(H), atol=1e-12)
    np.testing.assert_allclose(g, gd, atol=1e-12)
    assert _cap_rows(band, static, D, cols, np.zeros_like(on), ac, tgt, w2) == (static, 0.0)


def test_body_settings_read_the_old_robot_key(monkeypatch):
    """A robot JSON written before 0.1.9 names the per-robot body overrides ``arch_b_body``; it is still read, and
    ``two_stage_body`` wins when both are present."""
    from emr.robots import hoi_robot
    from emr.tasks.hoi import body_solver

    real = hoi_robot.HOIRobotConfig.load("unitree_h2_dex5")
    assert body_solver.ROBOT_KEY in real.raw and body_solver.LEGACY_ROBOT_KEY not in real.raw
    shipped = body_solver.settings("unitree_h2_dex5")["forearm_weight"]
    for raw, expect in (
        ({"arch_b_body": {"forearm_weight": 7.0}}, 7.0),
        ({"arch_b_body": {"forearm_weight": 7.0}, "two_stage_body": {"forearm_weight": 5.0}}, 5.0),
    ):
        stub = SimpleNamespace(
            **{k: getattr(real, k) for k in ("hand", "body")},
            raw={k: v for k, v in real.raw.items() if k != body_solver.ROBOT_KEY} | raw,
        )
        monkeypatch.setattr(hoi_robot.HOIRobotConfig, "load", classmethod(lambda cls, robot, _s=stub: _s))
        assert body_solver.settings("unitree_h2_dex5")["forearm_weight"] == expect != shipped


def _poses(rng, n):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.random(n, random_state=rng).as_matrix()
    T[:, :3, 3] = rng.normal(size=(n, 3))
    return T


def test_plan_helpers_and_merge():
    from emr.tasks.hoi.body_solver import palm_targets
    from emr.tasks.hoi.two_stage import (
        merge_q,
        plan_floating_q,
        plan_targets,
        pose_errors,
        refit_fingers,
    )
    from emr.tasks.hoi.scene import mirror_pose, palm_from_floating

    rng = np.random.default_rng(0)
    T, P = 5, 2
    parts = np.stack([_poses(rng, T) for _ in range(P)], axis=1)
    part = rng.integers(0, P, size=(T, 2))
    world = np.stack([_poses(rng, T) for _ in range(2)], axis=1)
    pip = np.stack([np.linalg.inv(parts[np.arange(T), part[:, k]]) @ world[:, k] for k in range(2)], axis=1)
    plan = SimpleNamespace(
        part=part,
        palm_in_part=pip,
        palm_free=np.stack([_poses(rng, T) for _ in range(2)], 1),
        blend=np.array([[1.0, 0.0]] * T),
        fingers=rng.normal(size=(T, 2, 3)),
    )
    np.testing.assert_allclose(plan_targets(plan, parts), world, atol=1e-12)
    bl = palm_targets(plan, parts)
    np.testing.assert_allclose(bl[:, 0], world[:, 0], atol=1e-12)
    np.testing.assert_allclose(bl[:, 1], plan.palm_free[:, 1], atol=1e-9)
    pos, ang = pose_errors(bl, world)
    assert np.all(pos[:, 0] < 1e-9) and np.all(ang[:, 0] < 1e-5) and np.all(pos[:, 1] > 0)

    hand_mirror = np.diag([1.0, -1.0, 1.0])
    clip = SimpleNamespace(part_poses=lambda: parts)
    fq = plan_floating_q(plan, clip, hand_mirror)
    assert fq["right"].shape == (T, 9)
    np.testing.assert_allclose(palm_from_floating(fq["right"]), world[:, 0], atol=1e-9)
    np.testing.assert_allclose(mirror_pose(palm_from_floating(fq["left"]), hand_mirror), world[:, 1], atol=1e-9)
    np.testing.assert_array_equal(fq["left"][:, 6:], plan.fingers[:, 1])

    names = ["b0", "b1", "r_f0", "r_f1", "r_f2", "l_f0", "l_f1", "l_f2"]
    hand_name = lambda n, side: n if side == "right" else "l_" + n[2:]  # noqa: E731
    q_body = np.arange(T * 9, dtype=float).reshape(T, 9)
    q = merge_q(q_body, ["b1", "b0"], plan.fingers, ["r_f0", "r_f1", "r_f2"], names, hand_name)
    np.testing.assert_array_equal(q[:, :7], q_body[:, :7])
    np.testing.assert_array_equal(q[:, 7:9], q_body[:, [8, 7]])
    np.testing.assert_array_equal(q[:, 9:12], plan.fingers[:, 0])
    np.testing.assert_array_equal(q[:, 12:], plan.fingers[:, 1])
    with pytest.raises(ValueError, match="b1"):
        merge_q(q_body[:, :8], ["b0"], plan.fingers, ["r_f0", "r_f1", "r_f2"], names, hand_name)

    refit = plan.fingers + 1.0
    mask = np.zeros((T, 2), dtype=bool)
    mask[1:4, 0] = True
    raw = refit_fingers(plan.fingers, refit, mask, 0.0)
    np.testing.assert_array_equal(raw[mask], refit[mask])
    np.testing.assert_array_equal(raw[~mask], plan.fingers[~mask])
    smooth = refit_fingers(plan.fingers, refit, mask, 2.0)
    np.testing.assert_array_equal(smooth[:, 1], plan.fingers[:, 1])
    d = smooth[:, 0] - plan.fingers[:, 0]
    assert np.all((d > 0) & (d < 1)) and np.all(np.abs(np.diff(d, axis=0)) < 0.35)


def _g1_wrist_case(mj, hoi_cfg, T=6, yaw_extra=0.0, yaw_q=None):
    """A result at the zero pose whose palm targets need wrist yaw ``yaw_extra`` past the achieved wrist's,
    and a human whose forearms lie along the robot's."""
    from emr.tasks.hoi import HOIResult

    names = list(mj.joint_names)
    q = np.zeros((T, 7 + len(names)))
    q[:, 2], q[:, 3] = 0.8, 1.0
    if yaw_q is not None:
        for side in ("right", "left"):
            q[:, 7 + names.index(f"{side}_wrist_yaw_joint")] = yaw_q
    mj.set_qpos(q[0, :3], q[0, 3:7], q[0, 7:])
    m = mj.model
    target = np.tile(np.eye(4), (T, 2, 1, 1))
    pos = {}
    for k, side in enumerate(("right", "left")):
        Re = mj.data.xmat[m.body(f"{side}_elbow_link").id].reshape(3, 3)
        Rw = mj.data.xmat[m.body(hoi_cfg.mount_parent(side)).id].reshape(3, 3)
        Rz = Rotation.from_euler("z", yaw_extra).as_matrix()
        target[:, k, :3, :3] = Re @ (Re.T @ Rw) @ Rz @ hoi_cfg.mount_transform(side)[:3, :3]
        e = mj.data.xpos[m.body(f"{side}_elbow_link").id]
        pos[f"{side}_elbow"], pos[f"{side}_wrist"] = e, e + 0.25 * Re[:, 0]
    order = list(pos)
    body = SimpleNamespace(positions=np.tile(np.stack([pos[n] for n in order]), (T, 1, 1)), index=order.index)
    res = HOIResult(
        robot="unitree_g1_sharpa_wave",
        method="two_stage",
        clip="s1_x_1",
        fps=30.0,
        q=q,
        joint_names=names,
        object_poses=np.tile(np.eye(4), (T, 1, 1)),
        extra={"palm_target": target, "palm_blend": np.ones((T, 2))},
    )
    return res, SimpleNamespace(body=body)


@NEEDS_G1_SHARPA
def test_wrist_bound_diagnostic():
    pytest.importorskip("mujoco")
    from emr.eval.robot_model import MjRobotModel
    from emr.robots.hoi_robot import HOIRobotConfig

    wrist_bound = _harness().wrist_bound
    mj, hoi_cfg = MjRobotModel("unitree_g1_sharpa_wave"), HOIRobotConfig.load("unitree_g1_sharpa_wave")
    lo, hi = mj.limits[list(mj.joint_names).index("right_wrist_yaw_joint")]
    res, clip = _g1_wrist_case(mj, hoi_cfg)
    wb = wrist_bound([res], [clip], mj, hoi_cfg)
    assert wb["hand_frames"] == 12 and wb["outside_box_pct"] == 0.0 and wb["at_limit_pct"] == 0.0
    assert wb["forearm_dev_deg"] < 1e-3 and wb["per_clip"]["s1_x_1"]["hand_frames"] == 12
    res, clip = _g1_wrist_case(mj, hoi_cfg, yaw_extra=hi + 0.2)
    assert wrist_bound([res], [clip], mj, hoi_cfg)["outside_box_pct"] == 100.0
    res, clip = _g1_wrist_case(mj, hoi_cfg, yaw_q=hi - np.radians(0.5))
    wb = wrist_bound([res], [clip], mj, hoi_cfg)
    assert wb["at_limit_pct"] == 100.0 and wb["outside_box_pct"] == 0.0
    res.extra["palm_blend"][:, :] = 0.5
    wb = wrist_bound([res], [clip], mj, hoi_cfg)
    assert wb["hand_frames"] == 0 and wb["forearm_dev_deg"] is None
    res.extra.pop("palm_target")
    assert wrist_bound([res], [clip], mj, hoi_cfg) is None


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
@pytest.mark.skipif(GRAB_PARTS is None, reason="EMR_GRAB_PARTS_DIR (a GRAB convex-parts folder) is not set")
@pytest.mark.parametrize("robot", ["unitree_g1_sharpa_wave", "unitree_h2_sharpa_wave"])
def test_two_stage_end_to_end(robot, tmp_path):
    pytest.importorskip("mujoco")
    from emr.datasets.hoi_clips import load_hoi_clip, parse_clip_id
    from emr.eval.hoi import build_context, evaluate_result
    from emr.robots.humanoid import HumanoidConfig
    from emr.tasks.hoi import RESULT_FORMAT, HOIResult, HOIRetargeter

    clip = load_hoi_clip(parse_clip_id("grab:s1/cup_drink_1@132-1018"), max_frames=40)
    rt = HOIRetargeter(robot, method="two_stage", config={"object_parts": str(GRAB_PARTS)})
    res = rt.retarget(clip)
    pipe = rt.method
    names = list(HumanoidConfig.load(robot).joint_names)
    T = clip.num_frames
    assert res.method == "two_stage" and res.joint_names == names and res.q.shape == (T, 7 + len(names))
    assert np.isfinite(res.q).all() and res.part_poses.shape == (T, 1, 4, 4) and res.object_scale == 1.0
    tm = res.timing
    assert tm["solve_s"] > 0 and tm["frames"] == T and tm["fps"] == pytest.approx(T / tm["solve_s"])
    assert tm["solve_s"] == pytest.approx(
        tm["scene_solve_s"] + tm["hand_solve_s"] + tm["body_solve_s"] + tm["refit_solve_s"]
    )
    assert res.meta["method"] == "two_stage" and tm["refit_compile_s"] >= 0.0
    assert res.diagnostics["refit"] in ("applied", "no misses")
    assert "object_parts" not in res.meta["settings"] and res.meta["object_parts"] == GRAB_PARTS.name
    F = len(pipe.hand_joint_names)
    assert res.extra["floating_q_right"].shape == (T, 6 + F) and res.extra["palm_target"].shape == (T, 2, 4, 4)
    for j in ("head_pitch_joint", "head_yaw_joint"):
        if j in names:
            assert np.all(res.q[:, 7 + names.index(j)] == 0.0)
    back = HOIResult.load(res.save(tmp_path))
    assert json.loads((tmp_path / f"{clip.name}.json").read_text(encoding="utf-8"))["format"] == RESULT_FORMAT
    np.testing.assert_array_equal(back.q, res.q)
    np.testing.assert_array_equal(back.extra["palm_blend"], res.extra["palm_blend"])
    fq = {s: res.extra[f"floating_q_{s}"] for s in ("right", "left")}
    row = evaluate_result(res, clip, build_context(robot), f1=False, floating_ref=fq)
    assert row["frames"] == T and np.isfinite(row["acc_rms"])
    assert row["limit_viol_frames"] == 0 and row["jump_frames"] == 0
    assert row["hands_palm_pos_vs_floating_contact"] is not None
