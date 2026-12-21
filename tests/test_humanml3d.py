"""Unit tests for HumanML3D Y-up pelvis-trans SMPL-X loader and converter CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import paths
from emr.datasets import humanml3d as hml
from emr.human.smplx import SMPLX_TO_WORLD, read_smplx_npz, smplx_forward_kinematics

REPO = Path(__file__).resolve().parents[1]


def _has_smplx_neutral() -> bool:
    return (paths.default_body_models_dir() / "smplx" / "SMPLX_NEUTRAL.npz").is_file()


needs_neutral = pytest.mark.skipif(
    not _has_smplx_neutral(),
    reason="SMPL-X neutral model not found (set EMR_BODY_MODELS_DIR or EMR_DATA_DIR)",
)


def _write_fake_hml(path: Path, T: int = 12, *, up: str = "y", pelvis_y_z: float = 0.90) -> np.ndarray:
    poses = np.zeros((T, 55, 3), dtype=np.float32)
    # Slight yaw around +Y in Y-up frame
    poses[:, 0, 1] = np.linspace(0.0, 0.3, T, dtype=np.float32)
    poses[:, 4, 0] = 0.2  # left knee flex
    trans = np.zeros((T, 3), dtype=np.float32)
    trans[:, 1] = pelvis_y_z
    trans[:, 2] = np.linspace(0.0, 0.5, T, dtype=np.float32)
    np.savez(
        path,
        poses=poses,
        trans=trans,
        betas=np.zeros(10, dtype=np.float32),
        gender=np.asarray("neutral"),
        mocap_frame_rate=np.float64(30.0),
        output_up=np.asarray(up),
        root_orient=poses[:, 0, :],
        pose_body=poses[:, 1:22, :].reshape(T, 63),
        source_file=np.asarray("/foreign/abs/path/humanml3d/motion272/000000.npy"),
        note=np.asarray(
            "Decoded from 272-dim motion representation. 'trans' is the recovered PELVIS JOINT trajectory."
        ),
    )
    return trans.astype(np.float64)


def test_detection_and_mirror_listing(tmp_path: Path):
    p0 = tmp_path / "000000.npz"
    pm = tmp_path / "M000000.npz"
    pz = tmp_path / "zup.npz"
    _write_fake_hml(p0, up="y")
    _write_fake_hml(pm, up="y")
    _write_fake_hml(pz, up="z")

    assert hml.is_humanml3d_smplx_npz(p0) is True
    assert hml.is_humanml3d_smplx_npz(pm) is True
    assert hml.is_humanml3d_smplx_npz(pz) is False

    both = hml.list_humanml3d_clips(tmp_path, include_mirrors=True)
    orig = hml.list_humanml3d_clips(tmp_path, include_mirrors=False)
    assert [p.name for p in orig] == ["000000.npz", "zup.npz"]
    assert [p.name for p in both] == ["000000.npz", "M000000.npz", "zup.npz"]


@needs_neutral
def test_read_humanml3d_yup_to_zup_and_pelvis_offset(tmp_path: Path):
    p0 = tmp_path / "000000.npz"
    pelvis_y = _write_fake_hml(p0, T=16, up="y", pelvis_y_z=0.92)
    params = hml.read_humanml3d_smplx(p0, ground=False)
    assert params.flat_hand_mean is True
    assert params.gender == "neutral"
    assert params.fps == 30.0
    # Foreign absolute source_file must NOT leak into meta.
    assert "source_file" not in params.meta
    assert params.meta["format"] == "humanml3d_smplx_npz"
    assert params.meta["is_mirror"] is False

    # Verify FK pelvis matches rotated Y-up pelvis exactly!
    fk = smplx_forward_kinematics(params)
    expected_pelvis_z = pelvis_y @ SMPLX_TO_WORLD.T
    np.testing.assert_allclose(fk["positions"][:, 0, :], expected_pelvis_z, atol=1e-6)
    # Up axis (+Y in local root) should align with world +Z
    r0 = Rotation.from_rotvec(params.poses[0, 0, :])
    np.testing.assert_allclose(r0.apply([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)


def test_rejects_zup_and_nonfinite(tmp_path: Path):
    pz = tmp_path / "bad_up.npz"
    _write_fake_hml(pz, up="z")
    with pytest.raises(ValueError, match="output_up='y'"):
        hml.read_humanml3d_smplx(pz)

    pn = tmp_path / "bad_nan.npz"
    poses = np.zeros((4, 55, 3), dtype=np.float32)
    trans = np.zeros((4, 3), dtype=np.float32)
    trans[1, 1] = np.nan
    np.savez(pn, poses=poses, trans=trans, output_up=np.asarray("y"), betas=np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        hml.read_humanml3d_smplx(pn)


@needs_neutral
def test_converter_cli_roundtrip(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _write_fake_hml(in_dir / "000001.npz", T=10, up="y", pelvis_y_z=0.90)

    spec = importlib.util.spec_from_file_location(
        "test_humanml3d_to_smplx", REPO / "scripts/data/locomotion/humanml3d_to_smplx.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(
        ["--humanml3d-dir", str(in_dir), "--out-dir", str(out_dir), "--workers", "1", "--ground"]
    )
    assert rc == 0
    converted = out_dir / "000001.npz"
    assert converted.is_file()
    p_back = read_smplx_npz(converted)
    assert p_back.flat_hand_mean is True
    assert p_back.poses.shape == (10, 55, 3)
    assert p_back.meta["source_file"] if "source_file" in p_back.meta else True
    assert not str(p_back.meta.get("converted_from", "")).startswith("/")

    _write_fake_hml(in_dir / "000002.npz", T=8, up="y", pelvis_y_z=0.90)
    (out_dir / "000002.npz").write_bytes(b"corrupt")
    rc2 = mod.main(
        ["--humanml3d-dir", str(in_dir), "--out-dir", str(out_dir), "--workers", "1", "--ground", "--skip-existing"]
    )
    assert rc2 == 0
    manifest = json.loads((out_dir / "_prep_manifest.json").read_text())
    by_name = {c["name"]: c for c in manifest["clips"]}
    assert set(by_name) == {"000001", "000002"}
    assert by_name["000001"]["resumed"] is True and by_name["000001"]["frames"] == 10
    assert by_name["000002"].get("resumed") is None and by_name["000002"]["frames"] == 8
    assert read_smplx_npz(out_dir / "000002.npz").poses.shape == (8, 55, 3)


def test_read_and_cli_skip_existing_without_body_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Asset-free test covering Y-up->Z-up transform, J0 offset, and --skip-existing manifest resume on CI."""
    j0 = np.array([0.01, -0.02, -0.25], dtype=np.float64)
    monkeypatch.setattr(hml, "_rest_pelvis", lambda betas, gender, model_dir: j0.copy())
    monkeypatch.setattr(hml, "_J0_CACHE", {})

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    pelvis_y = _write_fake_hml(in_dir / "000001.npz", T=10, up="y", pelvis_y_z=0.92)

    params = hml.read_humanml3d_smplx(in_dir / "000001.npz", ground=False)
    assert params.flat_hand_mean is True
    assert "source_file" not in params.meta
    np.testing.assert_allclose(params.trans, pelvis_y @ SMPLX_TO_WORLD.T - j0[None, :], atol=1e-6)
    r0 = Rotation.from_rotvec(params.poses[0, 0, :])
    np.testing.assert_allclose(r0.apply([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)

    spec = importlib.util.spec_from_file_location(
        "test_humanml3d_to_smplx_ci", REPO / "scripts/data/locomotion/humanml3d_to_smplx.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(["--humanml3d-dir", str(in_dir), "--out-dir", str(out_dir), "--workers", "1", "--no-ground"])
    assert rc == 0 and (out_dir / "000001.npz").is_file()

    _write_fake_hml(in_dir / "000002.npz", T=8, up="y", pelvis_y_z=0.90)
    (out_dir / "000002.npz").write_bytes(b"corrupt")
    rc2 = mod.main(
        ["--humanml3d-dir", str(in_dir), "--out-dir", str(out_dir), "--workers", "1", "--no-ground", "--skip-existing"]
    )
    assert rc2 == 0
    manifest = json.loads((out_dir / "_prep_manifest.json").read_text())
    by_name = {c["name"]: c for c in manifest["clips"]}
    assert set(by_name) == {"000001", "000002"}
    assert by_name["000001"]["resumed"] is True and by_name["000001"]["frames"] == 10
    assert by_name["000002"].get("resumed") is None and by_name["000002"]["frames"] == 8
