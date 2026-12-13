"""Mirror-symmetric self-collision capsules: the ``--mirror`` helpers of scripts/setup/fit_collision_capsules.py and
the symmetry of the shipped humanoids' capsule sets (configs/robots/collision/<robot>_capsules.yml)."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
import yaml

from emr import paths

pytest.importorskip("mujoco")

SCRIPT = paths.REPO_ROOT / "scripts" / "setup" / "fit_collision_capsules.py"
HUMANOIDS = ("unitree_g1", "unitree_h2", "booster_t1", "booster_k1", "agibot_a3", "agibot_x2", "tienkung", "limx_oli",
             "fourier_n1", "engineai_pm01", "engineai_t800", "roboparty_rp1",
             "unitree_r1", "unitree_r1_air")


def _load_script():
    spec = importlib.util.spec_from_file_location("emr_scripts_setup_fit_collision_capsules", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fc = _load_script()


def test_mirror_link_names():
    names = {"left_hip_pitch_link", "right_hip_pitch_link", "hip_pitch_l_link", "hip_pitch_r_link", "LINK_HIP_YAW_L",
             "LINK_HIP_YAW_R", "aaleft_elbow_link", "aaright_elbow_link", "torso_link", "LINK_HEAD_YAW"}
    assert fc.mirror_link("left_hip_pitch_link", names) == "right_hip_pitch_link"
    assert fc.mirror_link("hip_pitch_r_link", names) == "hip_pitch_l_link"
    assert fc.mirror_link("LINK_HIP_YAW_L", names) == "LINK_HIP_YAW_R"
    assert fc.mirror_link("aaright_elbow_link", names) == "aaleft_elbow_link"
    assert fc.mirror_link("torso_link", names) == "torso_link"  # centreline links map to themselves
    assert fc.mirror_link("LINK_HEAD_YAW", names) == "LINK_HEAD_YAW"


def test_symmetric_exclusions():
    names = {"left_knee_link", "right_knee_link", "pelvis", "left_wrist_link", "right_wrist_link"}
    report = {
        "left_knee_link / pelvis": {"geometry_overlap": 0.0},
        "pelvis / right_knee_link": {"geometry_overlap": 0.0},
        "left_wrist_link / pelvis": {"geometry_overlap": 0.0},
        "pelvis / right_wrist_link": {"geometry_overlap": 0.01},
    }
    out = fc.symmetric_exclusions([["left_knee_link", "pelvis"], ["left_wrist_link", "pelvis"]], report, names)
    # the knee pair gains its mirror; the wrist pair is dropped (its mirror's geometry does overlap)
    assert out == [["left_knee_link", "pelvis"], ["pelvis", "right_knee_link"]]


def test_symmetrize_makes_a_capsule_its_own_mirror_image():
    rot, pos = np.diag([1.0, -1.0, 1.0]), np.zeros(3)  # reflection across y = 0
    rng = np.random.default_rng(0)
    sample = rng.normal(size=(500, 3)) * [0.05, 0.03, 0.1]
    sample = np.concatenate([sample, sample @ rot.T])  # a symmetric point cloud
    caps = [(np.array([0.0, 0.01, -0.1]), np.array([0.0, 0.02, 0.1]), 0.05)]  # off the plane
    ((a, b, r),) = fc.symmetrize(caps, rot, pos, sample)
    np.testing.assert_allclose([a[1], b[1]], 0.0, atol=1e-12)
    assert np.min(fc.seg_dist(sample, a, b) - r) <= 0.0 and np.max(fc.seg_dist(sample, a, b) - r) <= 1e-9
    side = [
        (np.array([0.02, 0.05, 0.0]), np.array([0.02, 0.05, 0.1]), 0.02),
        (np.array([0.02, -0.06, 0.0]), np.array([0.02, -0.06, 0.1]), 0.03),
    ]  # a side-by-side pair
    c0, c1 = fc.symmetrize(side, rot, pos, sample)
    np.testing.assert_allclose(rot @ c0[0], c1[0], atol=1e-12)
    np.testing.assert_allclose(rot @ c0[1], c1[1], atol=1e-12)
    assert c0[2] == pytest.approx(c1[2])


def test_average_matched_pairs_capsules_by_their_ends():
    a = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.1),
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), 0.2),
    ]
    b = [
        (np.array([1.02, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), 0.25),  # a[1] listed first, ends reversed
        (np.array([0.0, 0.02, 0.0]), np.array([0.0, 0.0, 1.0]), 0.05),
    ]
    c0, c1 = fc.average_matched(a, b)
    np.testing.assert_allclose(np.concatenate(c0[:2]), [0.0, 0.01, 0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(np.concatenate(c1[:2]), [1.0, 0.0, 0.0, 1.01, 0.0, 1.0])
    assert (c0[2], c1[2]) == (0.1, 0.25)  # the larger radius of each matched pair


@pytest.mark.parametrize("robot", HUMANOIDS)
def test_capsule_sets_are_mirror_symmetric(robot):
    data = yaml.safe_load(
        (paths.CONFIG_DIR / "robots" / "collision" / f"{robot}_capsules.yml").read_text(encoding="utf-8")
    )
    assert data["meta"].get("mirror") is True
    caps = data["capsules"]
    for link, cs in caps.items():
        other = fc.mirror_link(link, caps)
        assert len(caps[other]) == len(cs), (link, other)
        assert sorted(c["radius"] for c in caps[other]) == pytest.approx(sorted(c["radius"] for c in cs), abs=2e-6)
    excluded = {tuple(sorted(p)) for p in data["exclude_pairs"]}
    assert excluded == {tuple(sorted(fc.mirror_link(x, caps) for x in p)) for p in excluded}
    assert data["meta"]["pair_check"]["pairs"]  # the false-contact check ran (A3's set used to have none)
