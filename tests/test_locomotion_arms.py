"""Arm segment rotations from the bones and the elbow plane (tasks/locomotion/arms.py, ``arm_frames``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.tasks.locomotion.arms import bone_arm_rotations
from extreme_motion_retargeting.tasks.locomotion.config import (
    ArmFramesSpec,
    LocomotionConfig,
    apply_joint_map,
    load_locomotion_config,
)

# An SMPL-X-like left arm: the rest bone points down and back in the shoulder's frame.
D0 = np.array([0.95, -0.265, -0.166]) / np.linalg.norm([0.95, -0.265, -0.166])
N0 = np.cross(D0, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(D0, [0.0, 0.0, 1.0]))


def _rot(v) -> np.ndarray:
    return Rotation.from_rotvec(v).as_matrix()


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0))))


def _arm(rs: np.ndarray, re: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rot = np.stack([rs, re, re])[None]
    pos = np.stack([np.zeros(3), rs @ D0 * 0.3, rs @ D0 * 0.3 + re @ D0 * 0.25])[None]
    upper, fore = bone_arm_rotations(rot, pos, (0, 1, 2))
    return upper[0], fore[0]


FLEX = _rot(N0 * 1.2)
WORLD = _rot([0.3, -0.2, 0.9])
TWIST = _rot(D0 * -0.5)


@pytest.mark.parametrize("name, rs, re, upper, fore", [
    ("rest pose keeps the identity", np.eye(3), np.eye(3), np.eye(3), np.eye(3)),
    ("a pure hinge flexion is kept", np.eye(3), FLEX, np.eye(3), FLEX),
    ("pronation inside the elbow is dropped", np.eye(3), FLEX @ _rot(D0 * 0.7), np.eye(3), FLEX),
    ("shoulder twist given back by the elbow goes to the shoulder", WORLD @ TWIST, WORLD @ FLEX, WORLD, WORLD @ FLEX),
    ("a straight arm keeps the shoulder's own twist", WORLD @ TWIST, WORLD @ TWIST, WORLD @ TWIST, WORLD @ TWIST),
])
def test_bone_arm_rotations(name, rs, re, upper, fore):
    u, f = _arm(rs, re)
    assert _angle(u, upper) < 1e-6 and _angle(f, fore) < 1e-6, name


def test_twist_split_between_shoulder_and_elbow_is_undone():
    """Any split of up to 55 deg of upper-arm twist and any pronation in the elbow: the upper arm and forearm
    come out as the arm's true frames, which differ by a hinge rotation about the rest axis."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        world = _rot(rng.normal(size=3))
        flex = _rot(N0 * rng.uniform(0.6, 2.4))
        rs = world @ _rot(D0 * np.radians(rng.uniform(-55, 55)))
        re = world @ flex @ _rot(D0 * rng.uniform(-1.5, 1.5))
        u, f = _arm(rs, re)
        assert _angle(u, world) < 1e-4 and _angle(f, world @ flex) < 1e-4


def test_perpendicular_plane_fades_into_the_shoulder_twist():
    """An elbow bending at 90 deg to the shoulder's own hinge axis keeps the shoulder twist, from both sides."""
    side = _rot(D0 * np.pi / 2) @ _rot(N0 * 1.0) @ _rot(D0 * -np.pi / 2)  # bend about an axis turned 90 deg
    for eps in (-1e-3, 1e-3):
        u, _ = _arm(np.eye(3), _rot(D0 * eps) @ side)
        assert _angle(u, np.eye(3)) < 0.5


def test_arm_frames_config_defaults_validation_and_joint_map():
    assert not ArmFramesSpec().enabled  # off unless a config enables it
    cfg = load_locomotion_config("smplx", "unitree_g1")
    assert cfg.arm_frames == ArmFramesSpec(enabled=True, blend_deg=35.0)
    data = {**cfg_dict(), "arm_frames": {"enabled": True, "chains": [["a", "b"]]}}
    with pytest.raises(ValueError, match="triples"):
        LocomotionConfig.from_dict(data)
    with pytest.raises(ValueError, match="blend_deg"):
        LocomotionConfig.from_dict({**cfg_dict(), "arm_frames": {"blend_deg": 95}})
    out = apply_joint_map(cfg_dict(), {"left_shoulder": "LeftArm", "left_elbow": "LeftForeArm", "left_wrist": "LeftHand"})
    assert out["arm_frames"]["chains"][0] == ["LeftArm", "LeftForeArm", "LeftHand"]
    soma = load_locomotion_config("soma", "unitree_g1")
    assert soma.arm_frames.chains[1] == ("RightArm", "RightForeArm", "RightHand")


def cfg_dict() -> dict:
    import json

    from extreme_motion_retargeting import paths

    return json.loads((paths.CONFIG_DIR / "locomotion" / "smplx_to_unitree_g1.json").read_text(encoding="utf-8"))
