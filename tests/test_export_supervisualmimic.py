"""EMR results -> SuperVisualMimic clips (emr.tasks.parkour.export_svm): the clip contract, the MJCF joint order,
resampling and velocities, the box fit of a heightfield and its variants, the direction commands and the CLI."""

from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest

from emr import paths
from emr.geometry import so3
from emr.geometry.terrain import Heightfield
from emr.robots.humanoid import HumanoidConfig
from emr.tasks.locomotion.result import LocomotionResult
from emr.tasks.parkour import ParkourResult
from emr.tasks.parkour.export_svm import (
    COMMAND_LABELS,
    active_window,
    angular_velocity_w,
    ascii_stem,
    continuous_quat,
    export_supervisualmimic_clip,
    heightfield_to_boxes,
    infer_direction_commands,
    mjcf_joint_names,
    resample_trajectory,
    resolve_joint_order,
)

RP1_MJCF = paths.ASSETS_DIR / "robots/roboparty_rp1/mjcf/robot.xml"
G1_MJCF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.xml"
needs_rp1 = pytest.mark.skipif(not RP1_MJCF.is_file(), reason="RoboParty RP1 assets not installed")
needs_g1 = pytest.mark.skipif(not G1_MJCF.is_file(), reason="Unitree G1 assets not installed")

RP1_MJCF_ORDER = [
    *(f"{side}_{j}_joint" for side in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                                                                    "ankle_pitch", "ankle_roll")),
    "waist_roll_joint",
    "waist_yaw_joint",
    *(f"{side}_{j}_joint" for side in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                                                    "elbow", "wrist_roll", "wrist_yaw",
                                                                    "wrist_pitch")),
]
# SuperVisualMimic's G1 order (``_G1_JOINT_NAMES`` of its scripts/php_to_npz.py)
G1_SVM_ORDER = [
    *(f"{side}_{j}_joint" for side in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                                                                    "ankle_pitch", "ankle_roll")),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(f"{side}_{j}_joint" for side in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                                                    "elbow", "wrist_roll", "wrist_pitch",
                                                                    "wrist_yaw")),
]
KEYS = {
    "fps": ((1,), np.float64),
    "root_pos_w": ((None, 3), np.float32),
    "root_quat_w": ((None, 4), np.float32),
    "root_lin_vel_w": ((None, 3), np.float32),
    "root_ang_vel_w": ((None, 3), np.float32),
    "joint_pos": ((None, None), np.float32),
    "joint_vel": ((None, None), np.float32),
    "terrain_boxes": ((None, 10, 10), np.float32),
    "vel_cmd": ((None, 15), np.float32),
}


def yaw_quat(yaw: np.ndarray) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=np.float64)
    return np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], axis=-1)


def walk(fps: float, seconds: float, speed: float, yaw_rate_dps: float = 0.0, backward: bool = False):
    """A root moving at ``speed`` along its heading (or against it) while turning at ``yaw_rate_dps``."""
    t = np.arange(int(seconds * fps)) / fps
    yaw = np.radians(yaw_rate_dps) * t
    heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    step = (-1.0 if backward else 1.0) * speed / fps * heading
    xy = np.cumsum(step, axis=0) - step[0]
    pos = np.concatenate([xy, np.full((len(t), 1), 0.75)], axis=1)
    return pos, yaw_quat(yaw)


def box_terrain(boxes, half=(3.0, 2.0), dx=0.04, floor=0.0) -> Heightfield:
    """A heightfield of ground-resting boxes ``(cx, cy, yaw_deg, lx, ly, h)`` (vertex inside: its height)."""
    nx, ny = int(round(2 * half[0] / dx)) + 1, int(round(2 * half[1] / dx)) + 1
    hf = Heightfield(np.full((nx, ny), floor), np.array([-half[0], -half[1]]), dx)
    xy = hf.grid_points()[..., :2]
    h = np.full((nx, ny), floor)
    for cx, cy, yaw, lx, ly, height in boxes:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        d = xy - (cx, cy)
        u, v = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
        h = np.where((np.abs(u) <= lx / 2) & (np.abs(v) <= ly / 2), np.maximum(h, floor + height), h)
    return Heightfield(h, hf.min_point, dx)


def rp1_result(terrain: Heightfield | None, fps: float = 30.0, seconds: float = 4.0) -> ParkourResult:
    names = list(HumanoidConfig.load("roboparty_rp1").joint_names)
    pos, quat = walk(fps, seconds, 0.8)
    pos[:, 0] -= 1.5
    joints = 0.1 * np.sin(np.arange(len(pos))[:, None] / fps + np.arange(len(names)))
    q = np.concatenate([pos, quat, joints], axis=1)
    return ParkourResult("roboparty_rp1", fps, q, names, "base_link", terrain=terrain)


# --------------------------------------------------------------------------- joints


@needs_rp1
def test_rp1_joints_follow_its_mjcf_not_its_urdf_config():
    urdf_order = list(HumanoidConfig.load("roboparty_rp1").joint_names)
    assert list(mjcf_joint_names(RP1_MJCF)) == RP1_MJCF_ORDER
    assert resolve_joint_order("roboparty_rp1", urdf_order) == RP1_MJCF_ORDER
    assert urdf_order != RP1_MJCF_ORDER and sorted(urdf_order) == sorted(RP1_MJCF_ORDER)


@needs_g1
def test_g1_mjcf_order_is_supervisualmimics():
    assert list(mjcf_joint_names(G1_MJCF)) == G1_SVM_ORDER
    assert resolve_joint_order("unitree_g1", list(HumanoidConfig.load("unitree_g1").joint_names)) == G1_SVM_ORDER


def test_mjcf_joint_names_follow_includes_and_frames(tmp_path):
    (tmp_path / "arm.xml").write_text(
        '<mujocoinclude><body name="arm"><joint name="c"/></body></mujocoinclude>', encoding="utf-8"
    )
    (tmp_path / "robot.xml").write_text(
        '<mujoco><default><joint damping="1"/></default><worldbody><body name="base"><freejoint name="root"/>'
        '<joint name="free2" type="free"/><body name="a"><joint name="a"/><frame><body name="b">'
        '<joint name="b" type="slide"/></body></frame><include file="arm.xml"/></body></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    assert mjcf_joint_names(tmp_path / "robot.xml") == ("a", "b", "c")


def test_joint_order_must_be_a_permutation():
    with pytest.raises(ValueError, match="not a permutation"):
        resolve_joint_order("roboparty_rp1", ["a", "b"], joint_order=["a", "c"])
    assert resolve_joint_order("roboparty_rp1", ["a", "b"], joint_order=["b", "a"]) == ["b", "a"]


# --------------------------------------------------------------------------- time and velocities


def test_resample_30_to_50_hz_matches_the_signal():
    fps, n = 30.0, 91  # 3 s
    t = np.arange(n) / fps
    pos = np.stack([np.sin(t), np.cos(0.7 * t), 0.75 + 0.1 * t**2], axis=1)
    joints = np.stack([np.sin(1.3 * t + k) for k in range(5)], axis=1)
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    angle = 1.5 * np.sin(0.8 * t) + 0.4 * t
    quat = so3.quat_exp(angle[:, None] * axis)
    quat[::3] *= -1.0  # sign flips the resampling must undo
    p50, q50, j50 = resample_trajectory(pos, quat, joints, fps, 50.0)
    t50 = np.arange(151) / 50.0
    assert len(p50) == len(q50) == len(j50) == 151
    np.testing.assert_allclose(p50, np.stack([np.sin(t50), np.cos(0.7 * t50), 0.75 + 0.1 * t50**2], axis=1), atol=2e-4)
    np.testing.assert_allclose(j50, np.stack([np.sin(1.3 * t50 + k) for k in range(5)], axis=1), atol=1e-3)
    truth = so3.quat_exp((1.5 * np.sin(0.8 * t50) + 0.4 * t50)[:, None] * axis)
    assert np.abs(np.sum(q50 * truth, axis=1)).min() > 1 - 1e-5
    assert q50[0, 0] >= 0 and np.sum(q50[1:] * q50[:-1], axis=1).min() > 0
    np.testing.assert_allclose(np.linalg.norm(q50, axis=1), 1.0, atol=1e-9)
    linear = resample_trajectory(pos, quat, joints, fps, 50.0, method="linear")
    np.testing.assert_allclose(linear[0], p50, atol=5e-3)


def test_continuous_quat_starts_with_positive_w():
    q = so3.quat_exp(np.linspace(0, 6, 50)[:, None] * np.array([0.0, 0.0, 1.0]))
    q[0] *= -1
    q[10:20] *= -1
    out = continuous_quat(q)
    assert out[0, 0] >= 0 and np.sum(out[1:] * out[:-1], axis=1).min() > 0
    assert np.abs(np.sum(out * q, axis=1)).min() > 1 - 1e-12


def test_angular_velocity_is_world_frame():
    fps = 50.0
    t = np.arange(100) / fps
    omega = np.array([0.4, -1.1, 2.0])
    base = so3.quat_exp(np.array([0.3, 0.2, -0.5]))
    quat = so3.quat_mul(so3.quat_exp(t[:, None] * omega), np.broadcast_to(base, (100, 4)))  # R(t) = exp(w t) R0
    np.testing.assert_allclose(angular_velocity_w(quat, fps), np.broadcast_to(omega, (100, 3)), atol=1e-9)


# --------------------------------------------------------------------------- terrain boxes


def test_flat_terrain_has_no_boxes():
    fit = heightfield_to_boxes(box_terrain([], floor=0.2))
    assert fit.boxes.shape == (0, 10) and fit.variants.shape == (0, 10, 10)
    assert fit.floor_z == pytest.approx(0.2)


def test_rotated_box_is_recovered():
    fit = heightfield_to_boxes(box_terrain([(0.4, -0.2, 30.0, 1.2, 0.6, 0.45)], floor=-0.05))
    assert fit.num_boxes == 1
    cx, cy, cz, qw, qx, qy, qz, sx, sy, sz = fit.boxes[0]
    assert fit.floor_z == pytest.approx(-0.05)
    assert sz == pytest.approx(0.45, abs=0.005) and cz == pytest.approx(sz / 2)
    assert np.hypot(cx - 0.4, cy + 0.2) < 0.04
    yaw = np.degrees(2 * np.arctan2(qz, qw))
    assert qx == qy == 0 and min(abs(yaw - 30), abs(yaw + 60)) < 3.0
    size = sorted([sx, sy])
    assert size == pytest.approx([0.6, 1.2], abs=0.06)
    assert fit.height_max_err_m < 0.02 and fit.height_rmse_m < 0.01


def test_boxes_and_ramp_fit_within_the_pool():
    hf = box_terrain([(-1.8, 0.0, 0.0, 0.5, 1.5, 0.3), (1.6, 1.0, 45.0, 0.6, 0.6, 0.8), (1.7, -1.2, 10, 0.8, 0.4, 0.2)])
    x = hf.grid_points()[..., 0]
    y = hf.grid_points()[..., 1]
    ramp = (np.abs(x + 0.2) <= 0.8) & (np.abs(y) <= 0.6)
    hf = Heightfield(np.where(ramp, np.maximum(hf.hf, 0.5 * (x + 1.0)), hf.hf), hf.min_point, hf.dx)
    fit = heightfield_to_boxes(hf, max_boxes=12)
    b = fit.variants
    assert 4 <= fit.num_boxes <= 12 and b.shape == (fit.num_boxes, 10, 10)
    assert np.all(b[..., 4:6] == 0) and np.allclose(np.linalg.norm(b[..., 3:7], axis=-1), 1.0, atol=1e-6)
    assert np.all(b[..., 9] > 0) and np.allclose(b[..., 2], b[..., 9] / 2)
    assert fit.height_max_err_m < 0.12 and fit.height_rmse_m < 0.03


def corners_xy(box: np.ndarray) -> np.ndarray:
    yaw = 2 * np.arctan2(box[6], box[3])
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    return np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * box[7:9] / 2 @ axes + box[:2]


def inside_xy(box: np.ndarray, xy: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    yaw = 2 * np.arctan2(box[6], box[3])
    d = xy - box[:2]
    u, v = d[..., 0] * np.cos(yaw) + d[..., 1] * np.sin(yaw), -d[..., 0] * np.sin(yaw) + d[..., 1] * np.cos(yaw)
    return (np.abs(u) <= box[7] / 2 + tol) & (np.abs(v) <= box[8] / 2 + tol)


def test_variants_widen_across_the_path_and_keep_the_support():
    hf = box_terrain([(0.0, 0.0, 0.0, 0.6, 1.0, 0.4), (0.0, 1.5, 0.0, 0.6, 0.6, 0.3)])
    x = np.linspace(-2.5, 2.5, 120)
    over = np.stack([x, np.zeros_like(x), np.full_like(x, 0.8)], axis=1)  # crosses box 0 along x
    beside = np.stack([x, np.full_like(x, 1.0), np.full_like(x, 0.05)], axis=1)  # a foot passing beside box 1
    reference = np.stack([over, beside], axis=1)
    fit = heightfield_to_boxes(hf, reference=reference, num_variants=10, seed=3)
    v = fit.variants
    assert v.shape == (2, 10, 10)
    np.testing.assert_array_equal(v[:, 0], fit.boxes)
    np.testing.assert_array_equal(v[..., 9], np.broadcast_to(fit.boxes[:, None, 9], (2, 10)))  # same heights
    for k in range(10):
        for i in range(2):
            assert inside_xy(v[i, k], corners_xy(v[i, 0])).all()  # never less support than variant 0
    crossed = np.argmin(np.abs(fit.boxes[:, 1]))
    widen = v[crossed, 1:, 8] - v[crossed, :1, 8]
    assert widen.max() > 0.05 and np.all(v[crossed, 1:, 7] == v[crossed, 0, 7])  # wider across the path only
    for k in range(10):  # the foot beside the other box never ends up inside it
        assert not inside_xy(v[1 - crossed, k], beside[:, :2], tol=0.05).any()
    again = heightfield_to_boxes(hf, reference=reference, num_variants=10, seed=3)
    np.testing.assert_array_equal(again.variants, v)
    assert fit.body_sink_m == 0.0 and fit.path_height_err_m < 0.01


# --------------------------------------------------------------------------- direction commands


@pytest.mark.parametrize(
    ("speed", "rate", "backward", "label"),
    [
        (0.0, 0.0, False, "stand"),
        (0.8, 0.0, False, "walk_forward"),
        (0.8, 45.0, False, "walk_left_45"),
        (0.8, -90.0, False, "walk_right_90"),
        (2.2, 0.0, False, "run_forward"),
        (2.2, 90.0, False, "run_left_90"),
        (0.6, 0.0, True, "backward"),
    ],
)
def test_direction_command(speed, rate, backward, label):
    pos, quat = walk(50.0, 4.0, speed, rate, backward)
    cmd = infer_direction_commands(pos, quat, 50.0)
    assert cmd.shape == (200, 15) and cmd.dtype == np.float32
    np.testing.assert_array_equal(cmd.sum(axis=1), 1.0)
    assert np.all(cmd[:, 12:] == 0)
    assert COMMAND_LABELS[int(np.bincount(cmd.argmax(axis=1)).argmax())] == label
    assert (cmd.argmax(axis=1) == COMMAND_LABELS.index(label)).mean() > 0.9


def test_direction_command_follows_a_walk_then_a_stop():
    pos, quat = walk(50.0, 3.0, 0.8)
    pos = np.concatenate([pos, np.repeat(pos[-1:], 150, axis=0)])
    quat = np.concatenate([quat, np.repeat(quat[-1:], 150, axis=0)])
    cmd = infer_direction_commands(pos, quat, 50.0).argmax(axis=1)
    assert cmd[:120].tolist() == [1] * 120 and cmd[-100:].tolist() == [0] * 100
    assert np.count_nonzero(np.diff(cmd)) == 1  # one switch, no flicker


# --------------------------------------------------------------------------- clips


@needs_rp1
def test_parkour_clip_keys_dtypes_and_order():
    floor = 0.03
    result = rp1_result(box_terrain([(0.0, 0.0, 0.0, 0.4, 1.2, 0.3)], floor=floor))
    result.q[:, 2] += floor
    arrays, fit = export_supervisualmimic_clip(result)
    assert set(arrays) == {*KEYS, "joint_names"}
    n = int(round((result.num_frames - 1) / 30 * 50)) + 1
    for key, (shape, dtype) in KEYS.items():
        a = arrays[key]
        assert a.dtype == dtype, key
        assert len(a.shape) == len(shape) and all(s is None or s == d for s, d in zip(shape, a.shape, strict=True))
        if key != "fps" and key != "terrain_boxes":
            assert a.shape[0] == n, key
    assert arrays["fps"].tolist() == [50.0]
    assert arrays["joint_names"].tolist() == RP1_MJCF_ORDER and arrays["joint_pos"].shape[1] == 28
    src = result.joint_names.index("left_knee_joint")
    np.testing.assert_allclose(arrays["joint_pos"][::5, RP1_MJCF_ORDER.index("left_knee_joint")],
                               result.dof_pos[::3, src], atol=1e-5)
    assert fit.floor_z == pytest.approx(floor) and fit.num_boxes == 1
    np.testing.assert_allclose(arrays["root_pos_w"][:, 2], 0.75, atol=1e-5)  # floor moved to z = 0
    np.testing.assert_allclose(arrays["root_lin_vel_w"][5:-5, 0], 0.8, atol=1e-3)
    np.testing.assert_allclose(arrays["root_ang_vel_w"], 0.0, atol=1e-5)
    assert arrays["terrain_boxes"][0, 0, 9] == pytest.approx(0.3, abs=0.005)
    assert arrays["vel_cmd"].argmax(axis=1).tolist().count(1) > 0.9 * n


@needs_g1
def test_locomotion_clip_stands_on_flat_ground():
    names = list(HumanoidConfig.load("unitree_g1").joint_names)
    pos, quat = walk(30.0, 2.0, 0.0)
    q = np.concatenate([pos, quat, np.zeros((len(pos), len(names)))], axis=1)
    arrays, fit = export_supervisualmimic_clip(LocomotionResult("unitree_g1", 30.0, q, names, "pelvis"), fps=50.0)
    assert arrays["terrain_boxes"].shape == (0, 10, 10) and fit.num_boxes == 0
    assert arrays["joint_names"].tolist() == G1_SVM_ORDER
    assert np.all(arrays["vel_cmd"][:, 0] == 1.0)


def idle_walk_idle(fps: float, before: float, moving: float, after: float):
    """Stand ``before`` s, walk 0.8 m/s for ``moving`` s, stand ``after`` s."""
    pos, quat = walk(fps, moving, 0.8)
    a, b = int(before * fps), int(after * fps)
    pos = np.concatenate([np.repeat(pos[:1], a, axis=0), pos, np.repeat(pos[-1:], b, axis=0)])
    quat = np.concatenate([np.repeat(quat[:1], a, axis=0), quat, np.repeat(quat[-1:], b, axis=0)])
    return pos, quat


def test_active_window_keeps_the_motion_and_its_padding():
    fps = 50.0
    pos, _ = idle_walk_idle(fps, 2.0, 2.0, 3.0)  # walking frames 100..199 of 350
    still = np.zeros((len(pos), 3))
    keep = active_window(pos, still, fps, 0.5)
    assert abs(keep.start - 75) <= 2 and abs(keep.stop - 225) <= 2
    assert active_window(pos, still, fps, 10.0) == slice(0, 350)  # clamped to the clip
    standing = np.repeat(pos[:1], 300, axis=0)
    assert active_window(standing, np.zeros((300, 3)), fps, 0.5) == slice(124, 175)  # the middle 1 s
    hop = standing.copy()
    hop[150:160, 2] += 0.1  # a jump in place: the root rises
    assert active_window(hop, np.zeros((300, 3)), fps, 0.5) == slice(125, 185)
    assert active_window(hop, np.zeros((300, 3)), fps, 0.2) == slice(129, 180)  # widened to 1 s
    wave = np.zeros((300, 3))
    wave[200:230, 1] = np.linspace(0, 1, 30)  # 1.7 rad/s
    keep = active_window(standing, wave, fps, 0.0)
    assert keep.start <= 200 and keep.stop >= 230 and keep.stop - keep.start >= 51


@needs_rp1
def test_trim_idle_s_cuts_the_standing_ends():
    names = list(HumanoidConfig.load("roboparty_rp1").joint_names)
    pos, quat = idle_walk_idle(30.0, 3.0, 2.0, 3.0)
    q = np.concatenate([pos, quat, np.zeros((len(pos), len(names)))], axis=1)
    result = ParkourResult("roboparty_rp1", 30.0, q, names, "base_link")
    full, _ = export_supervisualmimic_clip(result)
    cut, _ = export_supervisualmimic_clip(result, trim_idle_s=0.5)
    n = len(cut["joint_pos"])
    assert 145 <= n <= 160 < len(full["joint_pos"])  # 2 s walk + 2 x 0.5 s at 50 Hz
    start = active_window(full["root_pos_w"], full["joint_pos"], 50.0, 0.5).start
    for key in ("root_pos_w", "root_lin_vel_w", "joint_vel", "vel_cmd"):  # a slice of the whole clip
        np.testing.assert_array_equal(cut[key], full[key][start : start + n])
    stand = cut["vel_cmd"][:, 0].mean()
    assert stand < 0.4 < full["vel_cmd"][:, 0].mean()
    assert cut["terrain_boxes"].shape == (0, 10, 10) and cut["fps"].tolist() == [50.0]


def test_ascii_stem():
    assert ascii_stem("D0429_PKO001_长方形越障_低_01_Sk00_000") == "D0429_PKO001_01_Sk00_000"
    assert ascii_stem("D0429_侧空翻__01_Sk00_144") == "D0429_01_Sk00_144"
    assert ascii_stem("café run") == "cafe_run"


@needs_rp1
def test_cli_exports_a_clip_set(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "emr_test_export_svm", paths.REPO_ROOT / "scripts/tools/export_supervisualmimic.py"
    )
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "emr_test_export_svm", cli)
    spec.loader.exec_module(cli)
    preferred, other = tmp_path / "new", tmp_path / "old"
    box = box_terrain([(0.0, 0.0, 0.0, 0.4, 1.2, 0.3)])
    stems = [
        "D0429_PKO001_长方形越障_低_01_Sk00_000",
        "D0429_PKO001_长方形越障_低_02_Sk00_001",
        "D0429_侧空翻__01_Sk00_144",
    ]
    for stem, terrain in zip(stems, (box, box, None), strict=True):
        r = rp1_result(terrain, seconds=2.0)
        r.meta["human_meta"] = {"task": "flat" if terrain is None else "PKO001"}
        r.save(other / f"{stem}.npz")
    newer = rp1_result(box, seconds=3.0)
    newer.meta["human_meta"] = {"task": "PKO001"}
    newer.save(preferred / f"{stems[0]}.npz")
    out = tmp_path / "svm"
    argv = ["--input", str(preferred), str(other), "--out-dir", str(out), "--prefix", "rp1",
            "--test-clips", "PKO001_长方形越障_低_02", "--max-height-err", "0.05"]
    assert cli.main(argv) == 0
    train = sorted(p.name for p in (out / "train").glob("*.npz"))
    test = sorted(p.name for p in (out / "test").glob("*.npz"))
    assert train == ["rp1__D0429_PKO001_01_Sk00_000.npz", "rp1__flat_D0429_01_Sk00_144.npz"]
    assert test == ["rp1__D0429_PKO001_02_Sk00_001.npz"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in manifest["clips"]}
    first = by_name["rp1__D0429_PKO001_01_Sk00_000"]
    assert first["original"] == stems[0] and first["source"] == "new" and first["source_frames"] == 90
    assert first["num_boxes"] == 1 and first["height_max_err_m"] < 0.01
    assert manifest["splits"] == {"train": 2, "test": 1} and manifest["excluded"] == []
    with np.load(out / "train" / "rp1__flat_D0429_01_Sk00_144.npz") as clip:
        assert clip["terrain_boxes"].shape == (0, 10, 10)
        assert clip["joint_names"].tolist() == RP1_MJCF_ORDER
    with pytest.raises(FileExistsError):
        cli.main(argv)
    assert cli.main([*argv, "--overwrite", "--exclude", "Sk00_144"]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [e["original"] for e in manifest["excluded"]] == [stems[2]]
    assert not (out / "train" / "rp1__flat_D0429_01_Sk00_144.npz").exists()
