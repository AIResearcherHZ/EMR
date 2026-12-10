"""Streaming dexterous teleop (tasks/teleop/dexterous.py, scripts/teleop/dexterous.py): the inputs a stream sends
(--input-mode, the MANO hand-pose convention, the OakInk2 manifest), RP Hand polynomial coupling support, and the
acceleration rows that keep the command off the limiter's bang-bang."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.robots.config import RobotConfig
from extreme_motion_retargeting.tasks.teleop import (
    SHIPPED_DEXTEROUS_ROBOTS,
    DexterousTeleopConfig,
    HandTeleopFrame,
)
from extreme_motion_retargeting.tasks.teleop.dexterous import (
    DexterousTeleopRetargeter,
    _fit_poly_flex_jnp,
    _horner_jnp,
    teleop_unsupported_reason,
)


def _cli():
    spec = importlib.util.spec_from_file_location(
        "emr_teleop_dexterous_cli", paths.REPO_ROOT / "scripts" / "teleop" / "dexterous.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episode(T: int = 4, mirrored: bool = False) -> SimpleNamespace:
    rng = np.random.default_rng(0)
    hand = SimpleNamespace(
        keypoints=rng.normal(size=(T, 21, 3)) * 0.05,
        vertices=np.zeros((T, 778, 3)),
        vertex_normals=np.zeros((T, 778, 3)),
        fps=30.0,
    )
    mano = {
        "adapter": None,
        "global_orient": rng.normal(size=(T, 3)),
        "hand_pose": rng.normal(size=(T, 45)),
        "transl": rng.normal(size=(T, 3)),
    }
    return SimpleNamespace(hand=hand, mano_inputs=mano, meta={"mirrored": "x" if mirrored else None})


def test_rp_hand_teleop_support_and_unsupported_reason():
    assert teleop_unsupported_reason("rp_hand") is None
    assert teleop_unsupported_reason("sharpa_wave") is None
    assert "rp_hand" in SHIPPED_DEXTEROUS_ROBOTS

    wuji_msg = teleop_unsupported_reason("wuji_hand2")
    assert wuji_msg is not None and "offline-only" in wuji_msg and "scripts/retarget/dexterous.py" in wuji_msg

    humanoid_msg = teleop_unsupported_reason("unitree_g1")
    assert humanoid_msg is not None and "not a dexterous hand" in humanoid_msg

    with pytest.raises(FileNotFoundError):
        teleop_unsupported_reason("no_such_hand")


def test_cli_accepts_rp_hand_and_rejects_unknown_robot(capsys):
    cli = _cli()
    assert cli.SHIPPED_DEXTEROUS_ROBOTS == SHIPPED_DEXTEROUS_ROBOTS
    assert cli.parse_args(["--synthetic", "--robot", "rp_hand"]).robot == "rp_hand"
    with pytest.raises(SystemExit):
        cli.parse_args(["--synthetic", "--robot", "no_such_hand"])
    assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.parse_args(["--synthetic", "--robot", "wuji_hand2"])
    assert "offline-only" in capsys.readouterr().err
    assert cli.parse_args(["--synthetic", "--robot", "linker_hand_o6"]).robot == "linker_hand_o6"


def test_fit_poly_flex_matches_offline_fit_column_and_edge_cases():
    """Asset-free unit test of the inline projected 1-D Gauss-Newton solver on inconsistent targets,
    joint-limit boundaries, mixed linear/polynomial columns, and degenerate zero-derivative laws."""
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.solvers.jax_setup import enable_x64
    from extreme_motion_retargeting.tasks.dexterous.init import _fit_column

    enable_x64()
    fit_jit = jax.jit(_fit_poly_flex_jnp)

    rcfg = RobotConfig.load("rp_hand")
    laws = [((0.0, 1.0), rcfg.joint_coupling[f"finger{k}2"].polycoef) for k in (2, 3, 4, 5)]
    lo = np.zeros(4, dtype=np.float64)
    hi = np.array([1.27, 1.25, 1.25, 1.32], dtype=np.float64)

    pf_col = jnp.asarray([c for c in range(4) for _ in range(2)], dtype=jnp.int64)
    pf_coef_np = np.zeros((8, 3), dtype=np.float64)
    for c_i, (l0, l1) in enumerate(laws):
        pf_coef_np[2 * c_i, : len(l0)] = l0
        pf_coef_np[2 * c_i + 1, : len(l1)] = l1
    pf_dcoef_np = pf_coef_np[:, 1:] * np.array([1.0, 2.0])
    pf_coef = jnp.asarray(pf_coef_np)
    pf_dcoef = jnp.asarray(pf_dcoef_np)
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    # Inconsistent random (MCP, chord) targets with non-zero residuals + out-of-range targets for clipping.
    rng = np.random.default_rng(7)
    n = 500
    phi = np.zeros((n, 4, 2), dtype=np.float64)
    phi[:, :, 0] = rng.uniform(-0.3, 1.8, size=(n, 4))
    phi[:, :, 1] = rng.uniform(-0.3, 2.4, size=(n, 4))
    ref = np.column_stack(
        [np.clip(_fit_column(phi, [(c, 0, laws[c][0]), (c, 1, laws[c][1])], iters=25), lo[c], hi[c]) for c in range(4)]
    )
    max_err_deg = 0.0
    for i in range(n):
        tgt = phi[i].reshape(-1)
        th0 = np.array(
            [
                (laws[c][0][1] * tgt[2 * c] + laws[c][1][1] * (tgt[2 * c + 1] - laws[c][1][0]))
                / (laws[c][0][1] ** 2 + laws[c][1][1] ** 2)
                for c in range(4)
            ],
            dtype=np.float64,
        )
        got = np.asarray(fit_jit(jnp.asarray(th0), pf_col, pf_coef, pf_dcoef, jnp.asarray(tgt), lo_j, hi_j))
        assert np.all(got >= lo - 1e-12) and np.all(got <= hi + 1e-12)
        max_err_deg = max(max_err_deg, float(np.degrees(np.max(np.abs(got - ref[i])))))
    assert max_err_deg < 0.01

    # Mixed linear (col 0 untouched) + polynomial (col 1) + degenerate constant deg=0 / den=0 (col 2).
    assert np.allclose(np.asarray(_horner_jnp(jnp.asarray([[3.5]]), jnp.asarray([0.7]))), [3.5])
    mix_col = jnp.asarray([1, 1, 2], dtype=jnp.int64)
    mix_coef = jnp.asarray([[0.0, 1.0, 0.0], list(laws[0][1]), [0.4, 0.0, 0.0]], dtype=jnp.float64)
    mix_dcoef = jnp.asarray([[1.0, 0.0], [laws[0][1][1], 2.0 * laws[0][1][2]], [0.0, 0.0]], dtype=jnp.float64)
    mix_th0 = jnp.asarray([0.42, 0.5, 0.3], dtype=jnp.float64)
    mix_lo = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    mix_hi = jnp.asarray([1.0, 1.27, 1.0], dtype=jnp.float64)
    mix_got = np.asarray(
        fit_jit(mix_th0, mix_col, mix_coef, mix_dcoef, jnp.asarray([0.8, 1.1, 0.9]), mix_lo, mix_hi)
    )
    assert np.all(np.isfinite(mix_got))
    assert mix_got[0] == pytest.approx(0.42, abs=1e-12)
    assert mix_got[2] == pytest.approx(0.3, abs=1e-12)


def test_cli_input_mode_picks_what_a_dataset_frame_carries():
    cli = _cli()
    ep = _episode()
    kp = cli._episode_to_frames(ep, side="right", input_mode="keypoints")
    assert all(f.keypoints is not None and f.mano_pose is None and f.vertices is None for f in kp)
    np.testing.assert_array_equal(kp[2].keypoints, ep.hand.keypoints[2])
    mano = cli._episode_to_frames(ep, side="right", input_mode="mano")
    assert all(f.keypoints is None and f.vertices is None and f.mano_pose.shape == (48,) for f in mano)
    np.testing.assert_array_equal(
        mano[1].mano_pose, np.r_[ep.mano_inputs["global_orient"][1], ep.mano_inputs["hand_pose"][1]]
    )
    np.testing.assert_array_equal(mano[1].mano_trans, ep.mano_inputs["transl"][1])
    # a left hand loaded mirrored has MANO parameters of the mirrored scene only: its world keypoints
    left = cli._episode_to_frames(_episode(mirrored=True), side="left", input_mode="mano")
    assert all(f.mano_pose is None for f in left)
    np.testing.assert_allclose(left[0].keypoints, _episode().hand.keypoints[0] @ MIRROR_X)


def test_cli_finds_oakink2_clips_in_the_manifest(monkeypatch):
    """The OakInk2 manifest is a dict with a clip list (read_oakink2_manifest), not a list of clips."""
    cli = _cli()
    import extreme_motion_retargeting.datasets.oakink2 as oak

    seen = {}

    def fake_load(clip, root=None, *, mano_dir=None, fps=30.0, side="right", **kw):
        seen["clip"] = clip
        return _episode()

    monkeypatch.setattr(oak, "load_oakink2_clip", fake_load)
    args = SimpleNamespace(
        dataset="oakink2",
        clip="s01_O001_7415df22_1352_assemble",
        bimanual=False,
        side="right",
        input_mode="keypoints",
        fps=None,
        dataset_root=None,
        mano_dir=None,
        max_frames=None,
    )
    items, fps, label = cli._load_dataset_stream(args)
    assert seen["clip"]["id"] == args.clip and len(items) == 4 and label.startswith("oakink2_")
    args.clip = "no_such_clip"
    with pytest.raises(SystemExit, match="not found"):
        cli._load_dataset_stream(args)


def test_mano_frames_follow_the_flat_hand_mean_convention():
    """A MANO frame posed relative to the flat hand (the datasets' convention) gives the hand it was built from
    with mano_flat_hand_mean=True, and is several cm off at the fingertips with the MANO default."""
    from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path

    try:
        model = resolve_mano_path(None)
    except FileNotFoundError:
        pytest.skip("MANO model not installed")
    rng = np.random.default_rng(1)
    go, hp, tr = rng.normal(size=(1, 3)) * 0.3, rng.normal(size=(1, 45)) * 0.2, np.array([[0.0, 0.0, 0.3]])
    _, kp_ref = ManoAdapter(model, flat_hand_mean=True).forward(go, hp, None, tr)
    frame = HandTeleopFrame(side="right", mano_pose=np.r_[go[0], hp[0]], mano_trans=tr[0], timestamp=0.0)
    cfg = DexterousTeleopConfig.from_robot("sharpa_wave", input_mode="mano")
    flat = DexterousTeleopRetargeter(cfg.robot, config=cfg, mano_flat_hand_mean=True)
    np.testing.assert_allclose(flat._extract_raw_hand(frame, "right")[0], kp_ref[0], atol=1e-9)
    mean = DexterousTeleopRetargeter(cfg.robot, config=cfg)
    tips = [4, 8, 12, 16, 20]
    off = np.linalg.norm(mean._extract_raw_hand(frame, "right")[0][tips] - kp_ref[0][tips], axis=-1)
    assert off.mean() > 0.02


def test_smooth_stream_has_no_bang_bang():
    """Dex5-1 on the synthetic pinch stream: before the acceleration rows 89 % of the frames had a joint flip
    between the two ends of the limiter's acceleration box; now (nearly) none do, the command stays causal."""
    urdf = RobotConfig.load("unitree_dex5").urdf_path
    if not urdf.is_file():
        pytest.skip(f"unitree_dex5 URDF not installed: {urdf}")
    cli = _cli()
    items, fps = cli.generate_synthetic_dexterous_stream(num_frames=120, fps=60.0)
    cfg = DexterousTeleopConfig.from_robot("unitree_dex5", fps=fps)
    ret = DexterousTeleopRetargeter(cfg.robot, config=cfg)
    ret.calibrate(items[0])
    ret.reset()
    q = np.stack([ret.step(it, dt=1.0 / fps).joint_pos for it in items])
    acc = np.diff(q, 2, axis=0) * fps**2
    cap = np.abs(acc) >= 0.98 * float(cfg.acc_cap_theta_rad_s2)
    flip = cap[1:] & cap[:-1] & (np.sign(acc[1:]) != np.sign(acc[:-1]))
    assert flip.any(axis=1).mean() < 0.05
    assert np.isfinite(q).all()
