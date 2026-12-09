"""Streaming dexterous teleop (tasks/teleop/dexterous.py, scripts/teleop/dexterous.py): the inputs a stream sends
(--input-mode, the MANO hand-pose convention, the OakInk2 manifest), the offline-only RP Hand, and the
acceleration rows that keep the command off the limiter's bang-bang."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.tasks.teleop import DexterousTeleopConfig, HandTeleopFrame
from extreme_motion_retargeting.tasks.teleop.dexterous import DexterousTeleopRetargeter, teleop_unsupported_reason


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


def test_rp_hand_is_offline_only():
    msg = teleop_unsupported_reason("rp_hand")
    assert msg is not None and "offline-only" in msg and "scripts/retarget/dexterous.py" in msg
    assert teleop_unsupported_reason("sharpa_wave") is None
    with pytest.raises(ValueError, match="offline-only"):
        DexterousTeleopRetargeter("rp_hand")


def test_cli_rejects_rp_hand_with_the_reason(capsys):
    cli = _cli()
    with pytest.raises(SystemExit):
        cli.parse_args(["--synthetic", "--robot", "rp_hand"])
    assert "offline-only" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.parse_args(["--synthetic", "--robot", "no_such_hand"])
    assert "invalid choice" in capsys.readouterr().err
    assert cli.parse_args(["--synthetic", "--robot", "linker_hand_o6"]).robot == "linker_hand_o6"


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
