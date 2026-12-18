"""Unit and optional integration tests for ``emr.datasets.hoi_body`` and ``hoi_to_smplx.py``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from emr import paths
from emr.datasets import HOI_BODY_DATASETS
from emr.datasets.hoi_body import (
    DEFAULT_QUALITY_FILTER,
    audit_body_params,
    is_hoi_dataset_npz,
    list_hoi_body_clips,
    read_hoi_body,
    save_smplx_npz,
    simple_filter_body_params,
)
from emr.human.smplx import SMPLXParams, read_smplx_npz


def _write_fake_hoi_npz(
    path: Path,
    *,
    frames: int = 90,
    fps: float = 30.0,
    body_model: str = "smplx",
    dataset: str = "parahome",
    T: np.ndarray | None = None,
    betas_dim: int = 16,
    lhand_present: bool = False,
    rhand_present: bool = False,
    travel_x: float = 1.2,
    bad_val: bool = False,
) -> Path:
    t = np.linspace(0.0, 1.0, frames)
    bt = np.zeros((frames, 3), dtype=np.float32)
    bt[:, 0] = travel_x * t
    bt[:, 2] = 0.85 + 0.02 * np.sin(2 * np.pi * t)
    bp = np.zeros((frames, 63), dtype=np.float32)
    bp[:, 0] = 0.2 * np.sin(2 * np.pi * t)
    bgo = np.zeros((frames, 3), dtype=np.float32)
    bb = np.zeros(betas_dim, dtype=np.float32)
    if bad_val:
        bp[5, 0] = np.nan
    kwargs: dict = dict(
        schema_version=np.int32(2),
        clip_id=np.array(f"{dataset}__{path.stem}"),
        dataset=np.array(dataset),
        fps=np.float64(fps),
        T_world_from_src=np.eye(4, dtype=np.float32) if T is None else np.asarray(T, dtype=np.float32),
        body_model=np.array(body_model),
        body_gender=np.array("female"),
        body_betas=bb,
        body_global_orient=bgo,
        body_transl=bt,
        body_pose=bp,
        lhand_present=np.bool_(lhand_present),
        rhand_present=np.bool_(rhand_present),
    )
    if lhand_present:
        kwargs["lhand_pose"] = np.full((frames, 45), 0.1, dtype=np.float32)
    if rhand_present:
        kwargs["rhand_pose"] = np.full((frames, 45), -0.1, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **kwargs)
    return path


def test_exports_and_default_path_root(tmp_path, monkeypatch):
    assert HOI_BODY_DATASETS == ("omomo", "parahome", "grab", "arctic")
    monkeypatch.setenv(paths.HOI_DATASET_ENV, str(tmp_path / "hoi"))
    assert paths.default_hoi_dataset_dir() == tmp_path / "hoi"


def test_is_hoi_dataset_npz_and_read_variants(tmp_path):
    # AMASS-style npz is negative
    amass = tmp_path / "amass.npz"
    np.savez(
        amass,
        poses=np.zeros((10, 55, 3)),
        trans=np.zeros((10, 3)),
        betas=np.zeros(10),
        gender="neutral",
        fps=30.0,
    )
    assert not is_hoi_dataset_npz(amass)

    # Corrupt and 0-byte .npz files return False cleanly (no BadZipFile / EOFError)
    bad_zip = tmp_path / "corrupt.npz"
    bad_zip.write_bytes(b"PK\x03\x04truncated")
    empty = tmp_path / "empty.npz"
    empty.write_bytes(b"")
    assert not is_hoi_dataset_npz(bad_zip)
    assert not is_hoi_dataset_npz(empty)

    # Test OMOMO body_model alias
    om = _write_fake_hoi_npz(tmp_path / "omomo.npz", body_model="omomo_smplx24", dataset="omomo", betas_dim=16)
    assert is_hoi_dataset_npz(om)
    p_om = read_hoi_body(om)
    assert p_om.poses.shape == (90, 55, 3) and p_om.betas.shape == (16,) and p_om.flat_hand_mean is True
    assert p_om.meta["body_model_source"] == "omomo_smplx24" and p_om.meta["format"] == "hoi_dataset_npz"

    # ParaHome (20 betas truncated to 16 + hands copied)
    ph = _write_fake_hoi_npz(
        tmp_path / "ph.npz", dataset="parahome", betas_dim=20, lhand_present=True, rhand_present=True
    )
    p_ph = read_hoi_body(ph)
    assert p_ph.betas.shape == (16,)
    assert np.allclose(p_ph.poses[:, 25:40, :], 0.1)
    assert np.allclose(p_ph.poses[:, 40:55, :], -0.1)

    # Reject non-identity T_world_from_src, unsupported body_model, and non-finite arrays
    R_y2z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-identity"):
        read_hoi_body(_write_fake_hoi_npz(tmp_path / "nonid.npz", T=R_y2z))
    with pytest.raises(ValueError, match="body_model"):
        read_hoi_body(_write_fake_hoi_npz(tmp_path / "smplh.npz", body_model="smplh"))
    with pytest.raises(ValueError, match="non-finite"):
        read_hoi_body(_write_fake_hoi_npz(tmp_path / "nan.npz", bad_val=True))


def test_list_hoi_body_clips_tier_filter_and_rejection(tmp_path):
    for ds in ("omomo", "parahome", "grab"):
        _write_fake_hoi_npz(tmp_path / "original/motions" / ds / f"{ds}__a.npz", dataset=ds)
        _write_fake_hoi_npz(tmp_path / "original/motions" / ds / f"{ds}__b.npz", dataset=ds)
    tier_dir = tmp_path / "metadata/tiers"
    tier_dir.mkdir(parents=True)
    (tier_dir / "T0A_native_gt.jsonl").write_text(
        json.dumps({"dataset": "grab", "clip_id": "grab__grab__a", "clip_key": "grab__a"}) + "\n",
        encoding="utf-8",
    )
    assert len(list_hoi_body_clips("omomo", root=tmp_path)) == 2
    assert [p.stem for p in list_hoi_body_clips("grab", root=tmp_path)] == ["grab__a"]
    assert len(list_hoi_body_clips("grab", root=tmp_path, require_t0=False)) == 2
    with pytest.raises(ValueError, match="unsupported"):
        list_hoi_body_clips("hodome", root=tmp_path)


def test_audit_and_simple_filter_and_roundtrip(tmp_path):
    p = read_hoi_body(_write_fake_hoi_npz(tmp_path / "clean.npz", frames=90, travel_x=1.5))
    a = audit_body_params(p, DEFAULT_QUALITY_FILTER)
    assert a["passed"] is True and a["reasons"] == []

    # Inject a 1-frame wrist flip: fails raw audit, repaired by simple_filter with low distortion
    noisy_poses = p.poses.copy()
    noisy_poses[40, 21, 0] = 1.5
    noisy = SMPLXParams(
        poses=noisy_poses,
        trans=p.trans,
        betas=p.betas,
        gender=p.gender,
        fps=p.fps,
        flat_hand_mean=True,
        meta=p.meta,
    )
    a_bad = audit_body_params(noisy, DEFAULT_QUALITY_FILTER)
    assert not a_bad["passed"] and "ang_vel" in a_bad["reasons"]

    fixed, dist = simple_filter_body_params(noisy)
    assert audit_body_params(fixed, DEFAULT_QUALITY_FILTER)["passed"] is True
    assert dist["pos_p99_mm"] < 5.0 and dist["ang_p99_deg"] < 5.0

    # Inject a 5-frame teleport -> fails teleport_5fr
    tele_t = p.trans.copy()
    tele_t[30:, 0] += 1.0
    tele = SMPLXParams(
        poses=p.poses,
        trans=tele_t,
        betas=p.betas,
        gender=p.gender,
        fps=p.fps,
        flat_hand_mean=True,
        meta=p.meta,
    )
    assert "teleport_5fr" in audit_body_params(tele, DEFAULT_QUALITY_FILTER)["reasons"]

    # Static clip -> fails low_path_len
    stat = read_hoi_body(_write_fake_hoi_npz(tmp_path / "stat.npz", travel_x=0.05))
    assert "low_path_len" in audit_body_params(stat, DEFAULT_QUALITY_FILTER)["reasons"]

    # Save AMASS-style SMPL-X .npz and round-trip through read_smplx_npz (relative paths only)
    out = save_smplx_npz(p, tmp_path / "out.npz")
    rt = read_smplx_npz(out)
    assert rt.poses.shape == (90, 55, 3) and rt.flat_hand_mean is True
    assert np.allclose(rt.trans, p.trans, atol=1e-6)


def test_hoi_to_smplx_cli_audit_only(tmp_path):
    _write_fake_hoi_npz(tmp_path / "original/motions/omomo/omomo__ok.npz", dataset="omomo", body_model="omomo_smplx24")
    _write_fake_hoi_npz(
        tmp_path / "original/motions/omomo/omomo__stat.npz",
        dataset="omomo",
        body_model="omomo_smplx24",
        travel_x=0.02,
    )
    res = subprocess.run(
        [
            sys.executable,
            "scripts/data/locomotion/hoi_to_smplx.py",
            "--datasets",
            "omomo",
            "--hoi-root",
            str(tmp_path),
            "--workers",
            "1",
            "--audit-only",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=paths.REPO_ROOT,
    )
    assert "[omomo] listed=2 kept=1" in res.stdout and "drop_quality" in res.stdout


def test_hoi_to_smplx_skip_existing_preserves_manifest_and_recovers_corrupt(tmp_path):
    _write_fake_hoi_npz(tmp_path / "original/motions/omomo/omomo__a.npz", dataset="omomo", body_model="omomo_smplx24")
    _write_fake_hoi_npz(tmp_path / "original/motions/omomo/omomo__b.npz", dataset="omomo", body_model="omomo_smplx24")
    out_root = tmp_path / "out"
    base_cmd = [
        sys.executable,
        "scripts/data/locomotion/hoi_to_smplx.py",
        "--datasets",
        "omomo",
        "--hoi-root",
        str(tmp_path),
        "--out-dir",
        str(out_root),
        "--no-ground",
        "--workers",
        "1",
    ]
    subprocess.run(base_cmd, capture_output=True, text=True, check=True, cwd=paths.REPO_ROOT)

    # Corrupt one converted clip, keep the other intact, then re-run with --skip-existing.
    (out_root / "omomo" / "omomo__b.npz").write_bytes(b"truncated")
    subprocess.run([*base_cmd, "--skip-existing"], capture_output=True, text=True, check=True, cwd=paths.REPO_ROOT)

    manifest = json.loads((out_root / "omomo" / "_prep_manifest.json").read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in manifest["clips"]}
    assert sorted(by_name) == ["omomo__a", "omomo__b"]
    assert by_name["omomo__a"].get("resumed") is True
    assert not by_name["omomo__b"].get("resumed")
    assert read_smplx_npz(out_root / "omomo" / "omomo__b.npz").poses.shape == (90, 55, 3)


def test_real_hoi_dataset_integration():
    hoi_root = paths.default_hoi_dataset_dir()
    if not (hoi_root / "original/motions/omomo").is_dir():
        pytest.skip(f"hoi_dataset not available; set {paths.HOI_DATASET_ENV}")
    if not (paths.default_body_models_dir() / "smplx/SMPLX_NEUTRAL.npz").is_file():
        pytest.skip("SMPL-X body models not available")
    from emr.human.soma import load_motion_npz

    for ds in HOI_BODY_DATASETS:
        p = list_hoi_body_clips(ds, root=hoi_root)[0]
        motion = load_motion_npz(p)
        assert motion.human_model == "smplx" and motion.positions.shape[1] == 55
        assert np.isfinite(motion.positions).all()
