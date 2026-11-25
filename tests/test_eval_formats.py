"""The method-agnostic result format (eval/formats.py), on synthetic trajectories only."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.eval.formats import FORMAT, RetargetResult, is_result_file, load_result


def _qpos(t: int, n: int) -> np.ndarray:
    q = np.zeros((t, 7 + n))
    q[:, :3] = np.linspace(0.0, 1.0, t)[:, None] * [1.0, 0.0, 0.0] + [0.0, 0.0, 0.8]
    q[:, 3] = 1.0
    q[:, 7:] = np.arange(t * n).reshape(t, n) * 1e-3
    return q


def test_humanoid_result_roundtrip(tmp_path):
    names = [f"j{k}_joint" for k in range(5)]
    r = RetargetResult("gmr", "unitree_g1", 30.0, _qpos(12, 5), names, "datasets/locomotion/set/clip.npz",
                       reference_start=3, meta={"solve_s": 0.25, "fixed_joints": ["j4_joint"]})
    f = r.save(tmp_path / "out" / "clip.npz")
    assert is_result_file(f) and not is_result_file(tmp_path / "missing.npz")
    s = load_result(f)
    assert (s.method, s.robot, s.fps, s.joint_names, s.base_link) == ("gmr", "unitree_g1", 30.0, names, "pelvis")
    np.testing.assert_array_equal(s.qpos, r.qpos)
    assert s.reference_frames == (3, 15) and s.meta == {"fixed_joints": ["j4_joint"], "solve_s": 0.25}
    np.testing.assert_allclose(s.base_pos[-1], [1.0, 0.0, 0.8])
    assert s.base_quat_wxyz.shape == (12, 4) and s.joint_pos.shape == (12, 5)
    assert s.reference_path({"data": tmp_path}) == tmp_path / "datasets/locomotion/set/clip.npz"
    with pytest.raises(KeyError, match="reference root"):
        s.reference_path({"outputs": tmp_path})


def test_hand_result_fits_the_format(tmp_path):
    """A hand: the wrist link as the floating base, 22 finger joints."""
    names = [f"finger_{k}" for k in range(22)]
    r = RetargetResult("emr", "sharpa_wave", 30.0, _qpos(4, 22), names, "datasets/dexterous/grab/s1/apple.npz",
                       base_link="right_hand_C_MC")
    s = load_result(r.save(tmp_path / "hand.npz"))
    assert s.base_link == "right_hand_C_MC" and s.joint_pos.shape == (4, 22)


@pytest.mark.parametrize("change, match", [
    (dict(qpos=_qpos(5, 4)), "joints"),
    (dict(qpos=np.zeros((0, 10))), "no frames"),
    (dict(qpos=np.where(np.arange(10) == 8, np.nan, _qpos(5, 3))), "non-finite"),
    (dict(qpos=_qpos(5, 3) * [1, 1, 1, 2, 1, 1, 1, 1, 1, 1]), "unit quaternions"),
    (dict(joint_names=["a", "a", "b"]), "duplicates"),
    (dict(fps=0.0), "fps"),
    (dict(reference_start=-1), "reference_start"),
    (dict(reference="/abs/clip.npz"), "absolute"),
    (dict(meta={"notes": {"input": "C:\\data\\clip.npz"}}), "absolute"),
    (dict(method=""), "method"),
])
def test_validation(change, match):
    base = dict(method="m", robot="unitree_g1", fps=30.0, qpos=_qpos(5, 3), joint_names=["a", "b", "c"],
                reference="set/clip.npz")
    with pytest.raises(ValueError, match=match):
        RetargetResult(**{**base, **change}).validate()


def test_load_refuses_other_files(tmp_path):
    np.savez(tmp_path / "other.npz", q=np.zeros((2, 9)))
    with pytest.raises(ValueError, match=FORMAT):
        load_result(tmp_path / "other.npz")
    np.savez(tmp_path / "partial.npz", format=np.str_(FORMAT), qpos=np.zeros((2, 9)))
    with pytest.raises(ValueError, match="missing"):
        load_result(tmp_path / "partial.npz")
