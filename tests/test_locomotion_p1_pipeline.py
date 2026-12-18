"""Unit tests for the P1 flat-floor locomotion dataset scripts and OMOMO Unitree G1 preset."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from emr.tasks.locomotion.config import load_locomotion_config

REPO = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, REPO / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_omomo_unitree_g1_preset_only_changes_pelvis_rot_weight():
    base = load_locomotion_config(REPO / "src/emr/configs/locomotion/smplx_to_unitree_g1.json")
    omomo = load_locomotion_config(REPO / "src/emr/configs/locomotion/smplx_to_unitree_g1_omomo.json")
    assert omomo.name == "smplx_to_unitree_g1_omomo"
    assert omomo.human_model == base.human_model
    assert omomo.robot == base.robot
    assert len(omomo.frames) == len(base.frames)
    diffs = []
    for bf, of in zip(base.frames, omomo.frames, strict=True):
        assert bf.robot == of.robot
        assert bf.human == of.human
        assert bf.pos_weight == of.pos_weight
        if bf.rot_weight != of.rot_weight:
            diffs.append((of.robot, bf.rot_weight, of.rot_weight))
    assert diffs == [("pelvis", 200.0, 40.0)]


def test_humoto_support_regex_and_cli():
    mod = _load_script("scripts/data/locomotion/humoto_to_smplx.py", "test_humoto_to_smplx")
    assert mod.HUMOTO_SUPPORT_PAT.search("sit_on_chair-10")
    assert mod.HUMOTO_SUPPORT_PAT.search("carry_step_stool-22")
    assert mod.HUMOTO_SUPPORT_PAT.search("lean_on_sofa-01")
    assert not mod.HUMOTO_SUPPORT_PAT.search("carry_box_walk-05")
    args = mod.parse_args(["--humoto-root", "humoto_dir", "--workers", "2", "--audit-only"])
    assert args.workers == 2
    assert args.audit_only is True
    assert args.simple_filter is True


def test_humoto_zip_extraction_blocks_traversal(tmp_path: Path):
    import zipfile

    mod = _load_script("scripts/data/locomotion/humoto_to_smplx.py", "test_humoto_zip_safety")
    zpath = tmp_path / "humoto.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("humoto/seq_ok/seq_ok.glb", b"glb-bytes")
        zf.writestr("humoto/../escape.glb", b"bad")
    extract_dir = tmp_path / "extracted"
    found = mod.extract_selected_glbs(zpath, extract_dir, ["seq_ok", ".."])
    assert found == ["seq_ok"]
    assert (extract_dir / "humoto" / "seq_ok" / "seq_ok.glb").read_bytes() == b"glb-bytes"
    assert not (extract_dir / "escape.glb").exists()


def test_filter_flat_locomotion_rules_and_packed_roundtrip(tmp_path: Path):
    mod = _load_script("scripts/data/locomotion/filter_flat_locomotion.py", "test_filter_flat_locomotion")

    # Word-boundary check: "transition" must not match "sit"; support/terrain words must match.
    meta_csv = tmp_path / "seed_metadata_v004.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["move_name", "content_body_position", "content_props", "content_type_of_movement"],
        )
        w.writeheader()
        w.writerow(
            {
                "move_name": "walk_transition",
                "content_body_position": "standing transition",
                "content_props": "none",
                "content_type_of_movement": "walking",
            }
        )
        w.writerow(
            {
                "move_name": "sit_chair",
                "content_body_position": "sitting",
                "content_props": "chair",
                "content_type_of_movement": "idle",
            }
        )
        w.writerow(
            {
                "move_name": "walk_crutch",
                "content_body_position": "standing",
                "content_props": "crutches",
                "content_type_of_movement": "walking",
            }
        )
        w.writerow(
            {
                "move_name": "already_gone",
                "content_body_position": "lying",
                "content_props": "bed",
                "content_type_of_movement": "lying",
            }
        )
    extra = mod.classify_bones_seed_extra(meta_csv, base_removed={"already_gone"})
    assert sorted(extra) == ["sit_chair", "walk_crutch"]

    assert mod.omomo_low_pelvis_reason(np.array([0.8, 0.85, 0.9])) is None
    assert mod.omomo_low_pelvis_reason(np.array([0.30, 0.65, 0.70])) is not None
    assert mod.omomo_low_pelvis_reason(np.array([0.45, 0.48, 0.70])) is not None

    assert mod.humoto_exclusion_reason("walk_carry_box", np.array([0.75, 0.80, 0.85])) is None
    assert mod.humoto_exclusion_reason("move_step_stool_01", np.array([0.75, 0.80, 0.85])) is not None
    assert mod.humoto_exclusion_reason("sit_chair_01", np.array([0.55, 0.60, 0.62])) is not None
    assert mod.humoto_exclusion_reason("climb_up_01", np.array([0.75, 0.80, 1.15])) is not None

    # Packed npz filtering round-trip
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    q_a = np.ones((4, 36), dtype=np.float32)
    q_b = np.full((6, 36), 2.0, dtype=np.float32)
    q_c = np.full((5, 36), 3.0, dtype=np.float32)
    jnames = np.array([f"j{i}" for i in range(29)])
    np.savez(
        src / "part_000.npz",
        names=np.array(["a", "b", "c"]),
        start=np.array([0, 4, 10], dtype=np.int64),
        length=np.array([4, 6, 5], dtype=np.int64),
        q=np.concatenate([q_a, q_b, q_c], axis=0),
        joint_names=jnames,
        fps=np.float64(30.0),
    )
    rep = mod.filter_packed_npz(src, dst, {"b"}, per_pack=1)
    assert rep["kept_names"] == ["a", "c"]
    assert rep["removed_found"] == ["b"]
    assert rep["frames"] == 9
    assert rep["parts"] == 2
    with np.load(dst / "part_000.npz", allow_pickle=False) as z0:
        assert list(z0["names"]) == ["a"]
        np.testing.assert_array_equal(z0["q"], q_a)
    with np.load(dst / "part_001.npz", allow_pickle=False) as z1:
        assert list(z1["names"]) == ["c"]
        np.testing.assert_array_equal(z1["q"], q_c)


def test_locomotion_sharded_pack_and_validation(tmp_path: Path):
    mod = _load_script("scripts/retarget/locomotion_sharded.py", "test_locomotion_sharded")
    chunks = tmp_path / "chunks"
    (chunks / "s0").mkdir(parents=True)
    (chunks / "s1").mkdir(parents=True)
    jnames = np.array([f"j{i}" for i in range(29)])
    np.savez(
        chunks / "s0" / "u0000.npz",
        names=np.array(["m2", "m0"]),
        start=np.array([0, 3], dtype=np.int64),
        length=np.array([3, 2], dtype=np.int64),
        q=np.ones((5, 36), dtype=np.float32),
        joint_names=jnames,
        fps=np.float64(30.0),
    )
    np.savez(
        chunks / "s1" / "u0000.npz",
        names=np.array(["m1"]),
        start=np.array([0], dtype=np.int64),
        length=np.array([4], dtype=np.int64),
        q=np.full((4, 36), 2.0, dtype=np.float32),
        joint_names=jnames,
        fps=np.float64(30.0),
    )
    (chunks / "s0" / "status.json").write_text(json.dumps({"self_collision": True, "nonfinite_moves": []}))
    (chunks / "s1" / "status.json").write_text(json.dumps({"self_collision": True, "nonfinite_moves": []}))

    out_dir = tmp_path / "packed"
    summary = mod.pack_chunks(chunks, out_dir, expected_names=["m0", "m1", "m2"], per_pack=2)
    assert summary == {"moves": 3, "frames": 9, "parts": 2}
    idx = json.loads((out_dir / "index.json").read_text())
    assert idx["self_collision"] is True
    assert idx["parts"]["part_000.npz"]["first"] == "m0"
    assert idx["parts"]["part_000.npz"]["last"] == "m1"
    assert idx["parts"]["part_001.npz"]["first"] == "m2"

    with pytest.raises(ValueError, match="mismatch"):
        mod.pack_chunks(chunks, tmp_path / "bad_mismatch", expected_names=["m0", "m1", "m2", "m3"])

    # Non-finite rejection
    np.savez(
        chunks / "s1" / "u0000.npz",
        names=np.array(["m1"]),
        start=np.array([0], dtype=np.int64),
        length=np.array([4], dtype=np.int64),
        q=np.full((4, 36), np.nan, dtype=np.float32),
        joint_names=jnames,
        fps=np.float64(30.0),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        mod.pack_chunks(chunks, tmp_path / "bad_nan", expected_names=["m0", "m1", "m2"])

    # Cross-platform check: locomotion_sharded.py must use trim_heap (never hardcode libc.so.6) and expose --overwrite.
    src_text = (REPO / "scripts/retarget/locomotion_sharded.py").read_text(encoding="utf-8")
    assert "libc.so.6" not in src_text
    assert mod.parse_args(["--out-dir", str(out_dir), "--overwrite"]).overwrite is True
    assert mod.parse_args(["--out-dir", str(out_dir)]).overwrite is False
