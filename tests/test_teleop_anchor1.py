"""Tests for Archon Robotics Anchor 1 sparse H'_5 teleop, Protocol v5, Revo2 bridge, and mode='anchor5'."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import params, paths
from emr.human.body import HumanMotion
from emr.human.smplx import SMPLX_TO_WORLD
from emr.tasks.teleop import (
    ANCHOR1_FPS,
    ANCHOR1_G1_TPOSE,
    ANCHOR1_H_PRIME_LINKS,
    ANCHOR1_H_PRIME_TO_G1_LINK,
    ANCHOR1_HEADER_SIZE,
    ANCHOR1_HUMAN_SCALED_SCHEMA,
    ANCHOR1_LOCOMOTION_TELEOP_PRESET,
    ANCHOR1_PROTOCOL_VERSION,
    ANCHOR1_REVO2_SLOT_NAMES,
    ANCHOR1_REVO2_TELEOP_PRESET,
    ANCHOR1_REVO2_UPPER_LIMITS,
    ANCHOR1_V6_SCALE_MODE,
    ANCHOR1_VR5_LINKS,
    ANCHOR1_WINDOW_FRAMES,
    SHIPPED_LOCOMOTION_ROBOTS,
    Anchor1AsyncHandWorker,
    Anchor1CausalWindow,
    Anchor1SampleClock,
    Anchor1SparseMapper,
    Anchor1SparseTeleop,
    Anchor1WholeBodyTeleop,
    Anchor1ZMQPublisher,
    Anchor5Frame,
    CalibrationData,
    FullBodyFrame,
    LocomotionTeleopConfig,
    Pose,
    anchor1_hprime_teleop_config,
    anchor1_slots_to_revo2_joints,
    build_anchor1_command_message,
    build_anchor1_training_record,
    calibrate_anchor1_from_frames,
    calibrate_anchor1_from_motion,
    compute_unit_pdv,
    load_anchor1_hprime_npz,
    load_anchor1_scaler_json,
    pack_anchor1_v5_window,
    relocate_sparse_window,
    revo2_joints_to_anchor1_slots,
    save_anchor1_hprime_npz,
    save_anchor1_scaler_json,
    select_anchor1_vr5,
    unpack_anchor1_pose_message,
    unpack_anchor1_v5_window,
    validate_anchor1_timing,
    validate_anchor1_training_record,
)


def _load_script(name: str, rel: str):
    path = paths.REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_LOCO_CLI = _load_script("test_a1_loco_cli", "scripts/teleop/locomotion.py")
_DEX_CLI = _load_script("test_a1_dex_cli", "scripts/teleop/dexterous.py")
_A1_CLI = _load_script("test_a1_anchor1_cli", "scripts/teleop/anchor1.py")

_HAS_G1 = params.ROBOTS["unitree_g1"].model_path.is_file()
_HAS_REVO2 = params.ROBOTS["brainco_revo2"].model_path.is_file()


def _synthetic_soma_motion(num_frames: int = 30, fps: float = 60.0) -> HumanMotion:
    smplx_m = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=num_frames, fps=fps)
    rename = {
        "pelvis": "Hips",
        "spine1": "Spine1",
        "spine2": "Spine2",
        "spine3": "Chest",
        "neck": "Neck1",
        "head": "Head",
        "left_hip": "LeftLeg",
        "left_knee": "LeftShin",
        "left_ankle": "LeftFoot",
        "left_foot": "LeftToeBase",
        "right_hip": "RightLeg",
        "right_knee": "RightShin",
        "right_ankle": "RightFoot",
        "right_foot": "RightToeBase",
        "left_shoulder": "LeftArm",
        "left_elbow": "LeftForeArm",
        "left_wrist": "LeftHand",
        "right_shoulder": "RightArm",
        "right_elbow": "RightForeArm",
        "right_wrist": "RightHand",
    }
    soma_names = tuple(rename[n] for n in smplx_m.joint_names)
    return HumanMotion(
        human_model="soma",
        fps=smplx_m.fps,
        joint_names=soma_names,
        parents=smplx_m.parents.copy(),
        positions=smplx_m.positions.copy(),
        rotations=smplx_m.rotations.copy(),
        rest_positions=smplx_m.rest_positions.copy(),
        rest_up=smplx_m.rest_up.copy(),
        rest_ground=smplx_m.rest_ground,
        floor_z=smplx_m.floor_z,
        meta={"dataset": "synthetic_soma"},
    )


def test_anchor1_import_has_no_torch_jax_or_zmq() -> None:
    code = (
        "import sys, emr.tasks.teleop, emr.tasks.teleop.anchor1; "
        "print(int('torch' in sys.modules), int('jax' in sys.modules), int('zmq' in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0", "0"]


def test_anchor5_frame_and_config_derivation() -> None:
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=8, fps=50.0)
    a5 = Anchor5Frame.from_motion(motion, 3)
    assert a5.timestamp == pytest.approx(3.0 / 50.0)
    pos_vr5, quat_vr5 = a5.to_vr5_arrays()
    assert pos_vr5.shape == (5, 3) and pos_vr5.dtype == np.float32
    assert quat_vr5.shape == (5, 4) and quat_vr5.dtype == np.float32
    rt = Anchor5Frame.from_vr5_arrays(pos_vr5, quat_vr5, timestamp=a5.timestamp)
    np.testing.assert_allclose(rt.pelvis.pos, a5.pelvis.pos, atol=1e-6)
    np.testing.assert_allclose(rt.left_hand.quat_wxyz, a5.left_hand.quat_wxyz, atol=1e-6)

    f4 = a5.to_four_point_frame()
    assert f4.root_pos is not None and f4.root_rot is not None
    np.testing.assert_allclose(f4.root_pos, a5.pelvis.pos)
    np.testing.assert_allclose(f4.root_rot, a5.pelvis.quat_wxyz)

    for robot in SHIPPED_LOCOMOTION_ROBOTS:
        cfg = LocomotionTeleopConfig.from_robot(robot, mode="anchor5", human_model="smplx")
        assert cfg.mode == "anchor5"
        assert len(cfg.frames_by_role("chest")) == 0
        assert len(cfg.frames_by_role("limb")) == 0
        assert len(cfg.frames_by_role("root")) == 1
        assert len(cfg.frames_by_role("left_hand")) >= 1
        assert len(cfg.frames_by_role("right_hand")) >= 1

    hprime_cfg = anchor1_hprime_teleop_config("unitree_g1")
    assert hprime_cfg.mode == "anchor5" and hprime_cfg.fps == pytest.approx(ANCHOR1_FPS)
    assert hprime_cfg.causal_stance_lock is True
    assert hprime_cfg.input_kalman is not None
    for frame in hprime_cfg.frames:
        assert frame.rot_offset_wxyz == (1.0, 0.0, 0.0, 0.0)
    assert ANCHOR1_LOCOMOTION_TELEOP_PRESET["fps"] == 50.0
    assert ANCHOR1_REVO2_TELEOP_PRESET["fps"] == 50.0 and ANCHOR1_REVO2_TELEOP_PRESET["bimanual"] is True


def test_v6_calibration_mapper_and_pose_independent_recovery(tmp_path: Path) -> None:
    for motion in (
        _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=30, fps=60.0),
        _synthetic_soma_motion(num_frames=30, fps=60.0),
    ):
        cfg = calibrate_anchor1_from_motion(motion)
        assert cfg["config_version"] == "v6"
        assert cfg["scale_mode"] == ANCHOR1_V6_SCALE_MODE
        assert cfg["robot_type"] == "unitree_g1"
        assert set(cfg["joint_offsets"]) == set(ANCHOR1_H_PRIME_LINKS)

        # Scaler JSON interoperability round-trip.
        json_path = save_anchor1_scaler_json(cfg, tmp_path / f"{motion.human_model}_scaler.json")
        loaded = load_anchor1_scaler_json(json_path)
        mapper = Anchor1SparseMapper(loaded)

        # Exact G1 T-pose recovery at human rest pose (up to shared root-z translation).
        rest_world = motion.rest_positions @ SMPLX_TO_WORLD.T - np.array([0.0, 0.0, motion.rest_ground])
        if motion.human_model == "soma":
            table = {nm: nm for nm in ANCHOR1_H_PRIME_LINKS}
        else:
            from emr.tasks.teleop.anchor1 import ANCHOR1_SMPLX_TO_SOMA

            rev = {v: k for k, v in ANCHOR1_SMPLX_TO_SOMA.items()}
            table = {nm: rev[nm] for nm in ANCHOR1_H_PRIME_LINKS}
        pos_14 = np.stack([rest_world[motion.index(table[nm])] for nm in ANCHOR1_H_PRIME_LINKS])
        q_c = Rotation.from_matrix(SMPLX_TO_WORLD).as_quat(scalar_first=True)
        quat_14 = np.tile(q_c, (14, 1))
        hp_pos, hp_quat = mapper.map_soma_arrays(pos_14, quat_14)

        root_shift = hp_pos[0] - np.asarray(ANCHOR1_G1_TPOSE["pelvis"][0], dtype=np.float32)
        for i, name in enumerate(ANCHOR1_H_PRIME_LINKS):
            g1_pos, g1_q_xyzw = ANCHOR1_G1_TPOSE[ANCHOR1_H_PRIME_TO_G1_LINK[name]]
            np.testing.assert_allclose(hp_pos[i] - root_shift, g1_pos, atol=1e-5)
            g1_q_wxyz = np.array([g1_q_xyzw[3], g1_q_xyzw[0], g1_q_xyzw[1], g1_q_xyzw[2]])
            g1_q_wxyz /= np.linalg.norm(g1_q_wxyz)
            assert abs(float(np.dot(hp_quat[i], g1_q_wxyz))) > 1.0 - 1e-6

        # Pose-independent multi-frame calibration (NO T-pose frame included: frames 5..25 are bent/squatting!).
        bent_frames = [FullBodyFrame.from_motion(motion, t) for t in range(5, 25)]
        cfg_pi = calibrate_anchor1_from_frames(bent_frames, human_model=motion.human_model)
        assert cfg_pi["source_skeleton"]["max_bone_offset_std_m"] < 1e-5
        assert cfg_pi["joint_segment_transforms"]["LeftHand"]["scale"] == pytest.approx(
            cfg["joint_segment_transforms"]["LeftHand"]["scale"], rel=1e-4
        )
        assert cfg_pi["joint_segment_transforms"]["RightForeArm"]["scale"] == pytest.approx(
            cfg["joint_segment_transforms"]["RightForeArm"]["scale"], rel=1e-4
        )


def test_protocol_v5_wire_format_command_and_publisher() -> None:
    rng = np.random.default_rng(2026)
    pos_w = rng.normal(size=(ANCHOR1_WINDOW_FRAMES, 5, 3)).astype(np.float32)
    quat_w = rng.normal(size=(ANCHOR1_WINDOW_FRAMES, 5, 4)).astype(np.float32)
    quat_w /= np.linalg.norm(quat_w, axis=-1, keepdims=True)
    fidx = np.arange(5, 5 + ANCHOR1_WINDOW_FRAMES, dtype=np.int64)

    # Minimal 3-field packet.
    pkt_min = pack_anchor1_v5_window(pos_w, quat_w, fidx, topic="pose")
    assert pkt_min.startswith(b"pose")
    raw_hdr = pkt_min[4 : 4 + ANCHOR1_HEADER_SIZE].rstrip(b"\x00")
    hdr_json = json.loads(raw_hdr.decode("utf-8"))
    assert hdr_json["v"] == ANCHOR1_PROTOCOL_VERSION and hdr_json["endian"] == "le" and hdr_json["count"] == 1
    assert [f["name"] for f in hdr_json["fields"]] == ["sparse_position", "sparse_orientation", "frame_index"]
    unpacked = unpack_anchor1_v5_window(pkt_min)
    np.testing.assert_allclose(unpacked["sparse_position"], pos_w)
    np.testing.assert_allclose(unpacked["sparse_orientation"], quat_w, atol=1e-6)
    np.testing.assert_array_equal(unpacked["frame_index"], fidx)

    # Full packet with v5 timing + triggers + Revo2 hands.
    clock = Anchor1SampleClock()
    sids, stimes = [], []
    for k in range(ANCHOR1_WINDOW_FRAMES):
        sid, st = clock.observe(source_sequence=k, sample_time=10.0 + 0.02 * k)
        sids.append(sid)
        stimes.append(st)
    timing = validate_anchor1_timing(clock.fields(sids, stimes))
    lh = rng.uniform(0.0, 1.0, size=(ANCHOR1_WINDOW_FRAMES, 6)).astype(np.float32)
    rh = rng.uniform(0.0, 1.0, size=(ANCHOR1_WINDOW_FRAMES, 6)).astype(np.float32)

    sent: list[bytes] = []

    class _FakeSocket:
        def send(self, data: bytes) -> None:
            sent.append(data)

    pub = Anchor1ZMQPublisher(socket=_FakeSocket(), topic="pose")
    pkt_full = pub.send(
        pos_w,
        quat_w,
        fidx,
        timing=timing,
        left_trigger=0.3,
        right_trigger=0.8,
        left_hand_revo2=lh,
        right_hand_revo2=rh,
    )
    assert len(sent) == 1 and sent[0] == pkt_full
    full_u = unpack_anchor1_v5_window(pkt_full)
    np.testing.assert_allclose(full_u["left_hand_revo2"], lh)
    np.testing.assert_allclose(full_u["right_hand_revo2"], rh)
    np.testing.assert_allclose(full_u["left_trigger"], [0.3], atol=1e-6)
    np.testing.assert_allclose(full_u["right_trigger"], [0.8], atol=1e-6)
    np.testing.assert_array_equal(full_u["sparse_sample_id"], sids)

    # Validation guards.
    with pytest.raises(ValueError, match="consecutive"):
        pack_anchor1_v5_window(pos_w, quat_w, np.array([0, 1, 2, 4, 5], dtype=np.int64))
    with pytest.raises(ValueError, match="together"):
        pack_anchor1_v5_window(pos_w, quat_w, fidx, left_hand_revo2=lh)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pack_anchor1_v5_window(pos_w, quat_w, fidx, left_hand_revo2=lh + 1.5, right_hand_revo2=rh)

    # Command wire message round-trip.
    cmd_pkt = build_anchor1_command_message(start=True, stop=False, planner=False, pause=True, delta_heading=0.25)
    cmd_hdr, cmd_fields = unpack_anchor1_pose_message(cmd_pkt, topic="command")
    assert cmd_hdr["v"] == 1
    assert int(cmd_fields["start"][0]) == 1 and int(cmd_fields["pause"][0]) == 1
    assert float(cmd_fields["delta_heading"][0]) == pytest.approx(0.25)


def test_causal_window_relocate_and_unit_pdv() -> None:
    # Causal window + hemisphere continuity + repeat sample preservation.
    win = Anchor1CausalWindow(enforce_hemisphere=True)
    q_base = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 1))
    for k in range(6):
        sign = -1.0 if k % 2 == 1 else 1.0
        pos = np.full((5, 3), float(k) * 0.02, dtype=np.float32)
        win.append(pos, sign * q_base, k, source_sequence=min(k, 4), sample_time=1.0 + 0.02 * k)
    assert win.ready
    pw, qw, ids = win.arrays()
    assert pw.shape == (5, 5, 3) and qw.shape == (5, 5, 4)
    np.testing.assert_array_equal(ids, [1, 2, 3, 4, 5])
    # All consecutive quaternions stay in the same hemisphere despite alternating input signs.
    dots = np.sum(qw[1:] * qw[:-1], axis=-1)
    assert np.all(dots > 0.999)
    # Repeat source_sequence=4 preserved sample_id & sample_time on the last two slots.
    t_meta = win.timing()
    assert t_meta["sparse_sample_id"][-1] == t_meta["sparse_sample_id"][-2]
    assert t_meta["sparse_sample_time"][-1] == t_meta["sparse_sample_time"][-2]

    # Re-locate (Eq. 5): anchor root moves to robot_root_pos while preserving inter-body deltas and velocity.
    robot_root = np.array([1.25, -0.40, 0.78], dtype=np.float32)
    reloc = relocate_sparse_window(pw, robot_root, anchor_index=0)
    np.testing.assert_allclose(reloc[0, 0], robot_root, atol=1e-6)
    np.testing.assert_allclose(reloc - reloc[:, :1, :], pw - pw[:, :1, :], atol=1e-6)
    np.testing.assert_allclose(np.diff(reloc, axis=0), np.diff(pw, axis=0), atol=1e-6)

    # Unit-PDV (Eq. 9-12): exact match gives 0, calibrated H' preserves wrist directionality much better than noise.
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=40, fps=50.0)
    mapper = Anchor1SparseMapper.from_motion(motion)
    traj = mapper.map_motion(motion, target_fps=None)
    chest_rot = motion.rotations[:, motion.index("spine3")]
    h_wr = motion.positions[:, motion.index("left_wrist")]
    h_sh = motion.positions[:, motion.index("left_shoulder")]
    t_wr = traj.h_prime_position[:, ANCHOR1_H_PRIME_LINKS.index("LeftHand")]
    t_sh = traj.h_prime_position[:, ANCHOR1_H_PRIME_LINKS.index("LeftArm")]

    pdv_self = compute_unit_pdv(h_wr, h_sh, chest_rot, h_wr, h_sh)
    assert pdv_self["mean"] == pytest.approx(0.0, abs=1e-12)
    pdv_hp = compute_unit_pdv(h_wr, h_sh, chest_rot, t_wr, t_sh)
    rng = np.random.default_rng(7)
    pdv_corrupt = compute_unit_pdv(h_wr, h_sh, chest_rot, t_wr + rng.normal(scale=0.05, size=t_wr.shape), t_sh)
    assert pdv_hp["mean"] < 0.05 and pdv_hp["mean"] < pdv_corrupt["mean"]


def test_hprime_npz_and_training_sidecar_round_trip(tmp_path: Path) -> None:
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=36, fps=60.0)
    mapper = Anchor1SparseMapper.from_motion(motion)
    traj = mapper.map_motion(motion, target_fps=ANCHOR1_FPS)
    assert traj.fps == pytest.approx(ANCHOR1_FPS)
    assert traj.vr5_position.shape == (traj.num_frames, 5, 3)
    assert traj.h_prime_position.shape == (traj.num_frames, 14, 3)

    npz_path = save_anchor1_hprime_npz(traj, tmp_path / "clip_hprime.npz")
    with np.load(npz_path, allow_pickle=False) as raw:
        assert {
            "position",
            "quaternion",
            "h_prime_position",
            "h_prime_quaternion",
            "fps",
            "source",
            "source_fps",
        }.issubset(raw.files)
    loaded = load_anchor1_hprime_npz(npz_path)
    np.testing.assert_allclose(loaded.vr5_position, traj.vr5_position)
    np.testing.assert_allclose(loaded.h_prime_quaternion_wxyz, traj.h_prime_quaternion_wxyz)

    rec = build_anchor1_training_record(traj, source_frame_interval=None)
    assert rec["schema_version"] == ANCHOR1_HUMAN_SCALED_SCHEMA
    vr5_p, vr5_q = validate_anchor1_training_record(rec, expected_num_frames=traj.num_frames, expected_fps=ANCHOR1_FPS)
    np.testing.assert_allclose(vr5_p, traj.vr5_position, atol=1e-6)
    dots = np.abs(np.sum(vr5_q * traj.vr5_quaternion_wxyz, axis=-1))
    assert float(np.min(dots)) > 1.0 - 1e-6


def test_revo2_slot_mapping_and_bounds() -> None:
    assert ANCHOR1_REVO2_SLOT_NAMES == ("thumb_flex", "thumb_rot", "index", "middle", "ring", "pinky")
    # EMR order: [thumb_metacarpal, thumb_proximal, index, middle, ring, pinky]
    emr_q = np.array([0.77667, 0.5236, 0.705, 0.668101815, 0.67610623, 0.665999215], dtype=np.float64)
    slots = revo2_joints_to_anchor1_slots(emr_q)
    assert slots.dtype == np.float32 and slots.shape == (6,)
    np.testing.assert_allclose(slots, np.full(6, 0.5, dtype=np.float32), atol=1e-5)
    back = anchor1_slots_to_revo2_joints(slots)
    np.testing.assert_allclose(back, emr_q, atol=1e-5)

    # Verify thumb_flex / thumb_rot swap explicitly: thumb_proximal=max, thumb_metacarpal=0 -> slot[0]=1, slot[1]=0.
    thumb_curl = np.array([0.0, ANCHOR1_REVO2_UPPER_LIMITS[0], 0.0, 0.0, 0.0, 0.0])
    s_curl = revo2_joints_to_anchor1_slots(thumb_curl)
    np.testing.assert_allclose(s_curl, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

    # Clamping guard.
    clipped = revo2_joints_to_anchor1_slots(np.array([-0.5, 9.9, -0.1, 5.0, 0.0, 10.0]))
    assert np.all((clipped >= 0.0) & (clipped <= 1.0))


@pytest.mark.parametrize("denoise", ["none", "kalman", "one_euro"])
def test_sparse_teleop_strict_causality_and_denoising(denoise: str) -> None:
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=24, fps=50.0)
    frames_a = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    split = 12
    frames_b = list(frames_a)
    for t in range(split, len(frames_b)):
        shifted = {nm: Pose(p.pos + np.array([0.3, -0.2, 0.1]), p.quat_wxyz) for nm, p in frames_b[t].joints.items()}
        frames_b[t] = FullBodyFrame(shifted, timestamp=frames_b[t].timestamp)

    teleop = Anchor1SparseTeleop.from_motion(motion, fps=50.0, denoise=denoise)  # type: ignore[arg-type]
    out_a = [teleop.step(f, dt=0.02, sample_time=0.02 * i) for i, f in enumerate(frames_a)]
    teleop.reset()
    out_b = [teleop.step(f, dt=0.02, sample_time=0.02 * i) for i, f in enumerate(frames_b)]
    for t in range(split):
        np.testing.assert_array_equal(out_a[t].vr5_pos, out_b[t].vr5_pos)
        np.testing.assert_array_equal(out_a[t].vr5_quat_wxyz, out_b[t].vr5_quat_wxyz)

    # Ready from frame 4 (5th frame) onward.
    assert [r.window_ready for r in out_a[:4]] == [False, False, False, False]
    assert all(r.window_ready and r.packet is not None for r in out_a[4:])
    stats = teleop.latency_stats()
    assert stats.count == len(frames_a) and stats.p50_ms < 5.0


def test_anchor1_cli_and_locomotion_anchor5_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "anchor1_out"
    rc = _A1_CLI.main(
        ["--synthetic", "--max-frames", "16", "--pose-independent", "--denoise", "kalman", "--out-dir", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / "synthetic_hprime.npz").is_file()
    assert (out_dir / "synthetic_scaler.json").is_file()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["frames"] == 16 and summary["packets_emitted"] == 12
    assert summary["unit_pdv"]["mean_wrist_unit_pdv"] < 0.05

    # Replay the exported hprime.npz directly via --hprime.
    replay_dir = tmp_path / "anchor1_replay"
    rc2 = _A1_CLI.main(["--hprime", str(out_dir / "synthetic_hprime.npz"), "--out-dir", str(replay_dir)])
    assert rc2 == 0
    assert json.loads((replay_dir / "summary.json").read_text(encoding="utf-8"))["packets_emitted"] == 12

    # scripts/teleop/anchor1.py rejects --async-hands without --with-revo2.
    with pytest.raises(SystemExit):
        _A1_CLI.parse_args(["--synthetic", "--async-hands"])

    # scripts/teleop/locomotion.py accepts --mode anchor5.
    loco_args = _LOCO_CLI.parse_args(["--synthetic", "--robot", "unitree_g1", "--mode", "anchor5", "--max-frames", "8"])
    assert loco_args.mode == "anchor5"
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=8, fps=50.0)
    a5_frames = _LOCO_CLI.build_stream_frames(motion, mode="anchor5", omit_root_pos=False)
    assert len(a5_frames) == 8 and isinstance(a5_frames[0], Anchor5Frame)


def test_dual_thread_hand_worker_nonblocking_and_fault_isolation() -> None:
    import threading
    import time
    from types import SimpleNamespace

    from emr.tasks.teleop import HandTeleopFrame, LatencyStats

    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=16, fps=50.0)
    body_frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    valid_kp = np.zeros((21, 3), dtype=np.float64)
    valid_kp[9] = [0.0, 0.08, 0.0]
    valid_kp[5] = [0.0, 0.08, 0.03]
    valid_kp[17] = [0.0, 0.08, -0.03]

    class _FakeBimanualRetargeter:
        def __init__(self) -> None:
            self.delay_s = 0.0
            self.fail_next_value_error = False
            self.warmup_tid: int | None = None
            self.step_tids: list[int] = []
            self.reset_count = 0
            self.call_idx = 0

        def warmup(self) -> float:
            self.warmup_tid = threading.get_ident()
            return 0.01

        def reset(self) -> None:
            self.reset_count += 1
            self.call_idx = 0

        def latency_stats(self) -> LatencyStats:
            return LatencyStats.from_samples_ms([1.0], compile_s=0.01)

        def step_bimanual(self, right_frame: HandTeleopFrame, left_frame: HandTeleopFrame, dt: float | None = None):
            self.step_tids.append(threading.get_ident())
            if self.delay_s > 0.0:
                time.sleep(self.delay_s)
            if self.fail_next_value_error:
                self.fail_next_value_error = False
                raise ValueError("keypoints have no palm frame")
            self.call_idx += 1
            val = min(0.1 * self.call_idx, 0.9)
            q_r = np.array([val, val, val, val, val, val], dtype=np.float64)
            q_l = np.array([val * 0.5] * 6, dtype=np.float64)
            return SimpleNamespace(joint_pos=q_r, left_joint_pos=q_l)

    main_tid = threading.get_ident()
    fake = _FakeBimanualRetargeter()
    sparse = Anchor1SparseTeleop.from_motion(motion, fps=50.0, denoise="none")
    with Anchor1WholeBodyTeleop(sparse, hand_retargeter=fake, async_hands=True, hand_stale_timeout_s=0.5) as wb:
        assert isinstance(wb.hand_worker, Anchor1AsyncHandWorker)
        wb.warmup()
        assert fake.warmup_tid is not None and fake.warmup_tid != main_tid

        rh = HandTeleopFrame(side="right", keypoints=valid_kp)
        lh = HandTeleopFrame(side="left", keypoints=valid_kp)

        # 1. Slow hand solve (35 ms) must NOT block the 50 Hz body thread.
        fake.delay_s = 0.035
        body_times_ms: list[float] = []
        for idx in range(6):
            res = wb.step(body_frames[idx], right_hand=rh, left_hand=lh, dt=0.02, sample_time=0.02 * idx)
            body_times_ms.append(res.latency_ms)
            assert res.left_hand_revo2 is not None and res.right_hand_revo2 is not None
        assert float(np.median(body_times_ms)) < 10.0, f"body thread blocked on hand solver: {body_times_ms}"
        assert wb.flush_hands(timeout_s=2.0)
        diag = wb.hand_diagnostics()
        assert diag["mode"] == "async" and diag["solve_count"] >= 1 and diag["overwritten_count"] >= 1
        assert all(tid == fake.warmup_tid for tid in fake.step_tids)

        # 2. Fault isolation: collapsed palm ValueError holds last valid slots without crashing.
        fake.delay_s = 0.0
        wb.step(body_frames[6], right_hand=rh, left_hand=lh, dt=0.02, sample_time=0.12)
        assert wb.flush_hands(timeout_s=2.0)
        good_synced = wb.step(body_frames[7], dt=0.02, sample_time=0.14)
        assert good_synced.right_hand_revo2 is not None and float(np.max(good_synced.right_hand_revo2)) > 0.0

        fake.fail_next_value_error = True
        wb.step(body_frames[8], right_hand=rh, left_hand=lh, dt=0.02, sample_time=0.16)
        assert wb.flush_hands(timeout_s=2.0)
        held = wb.step(body_frames[9], dt=0.02, sample_time=0.18)
        assert held.right_hand_revo2 is not None
        np.testing.assert_allclose(held.right_hand_revo2, good_synced.right_hand_revo2)
        assert wb.hand_diagnostics()["drop_count"] == 1

        # 3. Reset clears state cleanly on worker thread.
        wb.reset()
        assert wb.hand_diagnostics()["solve_count"] == 0 and fake.reset_count >= 1

    assert wb.hand_worker is not None and not wb.hand_worker.is_running

    # Single-thread hold_on_hand_error=True vs False.
    fake_sync = _FakeBimanualRetargeter()
    wb_sync = Anchor1WholeBodyTeleop(
        Anchor1SparseTeleop.from_motion(motion, fps=50.0),
        hand_retargeter=fake_sync,
        async_hands=False,
        hold_on_hand_error=True,
    )
    rh = HandTeleopFrame(side="right", keypoints=valid_kp)
    lh = HandTeleopFrame(side="left", keypoints=valid_kp)
    ok_res = wb_sync.step(body_frames[0], right_hand=rh, left_hand=lh, dt=0.02, sample_time=0.0)
    fake_sync.fail_next_value_error = True
    held_sync = wb_sync.step(body_frames[1], right_hand=rh, left_hand=lh, dt=0.02, sample_time=0.02)
    assert held_sync.hand_stale is True and wb_sync.hand_diagnostics()["drop_count"] == 1
    assert ok_res.right_hand_revo2 is not None and held_sync.right_hand_revo2 is not None
    np.testing.assert_allclose(held_sync.right_hand_revo2, ok_res.right_hand_revo2)


@pytest.mark.skipif(not _HAS_G1, reason="Unitree G1 robot asset not installed")
def test_anchor5_g1_retargeting_and_direct_hprime_tracking() -> None:
    from emr.tasks.teleop import LocomotionTeleopRetargeter

    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=20, fps=50.0)
    # 1. Human Anchor5Frame -> Unitree G1 (no chest tracker!).
    rt = LocomotionTeleopRetargeter(
        "unitree_g1", mode="anchor5", human_model="smplx", **ANCHOR1_LOCOMOTION_TELEOP_PRESET
    )
    a5_frames = [Anchor5Frame.from_motion(motion, t) for t in range(motion.num_frames)]
    rt.calibrate_from_frame(a5_frames[0], floor_z=0.0)
    rt.warmup()
    rt.reset()
    steps = [rt.step(f, dt=0.02) for f in a5_frames]
    mean_hand_mm = (
        float(np.mean([0.5 * (s.ee_pos_error_m["left_hand"] + s.ee_pos_error_m["right_hand"]) for s in steps])) * 1e3
    )
    mean_foot_mm = (
        float(np.mean([0.5 * (s.ee_pos_error_m["left_foot"] + s.ee_pos_error_m["right_foot"]) for s in steps])) * 1e3
    )
    assert mean_hand_mm < 15.0, f"anchor5 mean hand error too high: {mean_hand_mm:.2f} mm"
    assert mean_foot_mm < 15.0, f"anchor5 mean foot error too high: {mean_foot_mm:.2f} mm"
    assert all(np.isfinite(s.q).all() for s in steps)

    # 2. Calibrated Anchor 1 H'_5 -> Unitree G1 29-DoF R via anchor1_hprime_teleop_config().
    mapper = Anchor1SparseMapper.from_motion(motion)
    traj = mapper.map_motion(motion, target_fps=50.0)
    hp_cfg = anchor1_hprime_teleop_config("unitree_g1", fps=50.0)
    hp_cal = CalibrationData(1.0, 1.0, 0.0, human_floor_z=0.0, human_ankle_height=hp_cfg.robot_config.ankle_height)
    hp_rt = LocomotionTeleopRetargeter("unitree_g1", config=hp_cfg, calibration=hp_cal)
    hp_rt.warmup()
    hp_rt.reset()
    hp_steps = [hp_rt.step(f, dt=0.02) for f in traj.to_anchor5_frames()]
    hp_hand_mm = (
        float(np.mean([0.5 * (s.ee_pos_error_m["left_hand"] + s.ee_pos_error_m["right_hand"]) for s in hp_steps]))
        * 1e3
    )
    hp_foot_mm = (
        float(np.mean([0.5 * (s.ee_pos_error_m["left_foot"] + s.ee_pos_error_m["right_foot"]) for s in hp_steps]))
        * 1e3
    )
    assert hp_hand_mm < 20.0, f"H'_5 direct G1 hand error too high: {hp_hand_mm:.2f} mm"
    assert hp_foot_mm < 20.0, f"H'_5 direct G1 foot error too high: {hp_foot_mm:.2f} mm"
    assert len(ANCHOR1_VR5_LINKS) == 5
    vr5_p, _ = select_anchor1_vr5(traj.h_prime_position[0], traj.h_prime_quaternion_wxyz[0])
    np.testing.assert_allclose(vr5_p, traj.vr5_position[0])


@pytest.mark.skipif(not _HAS_REVO2, reason="BrainCo Revo2 robot asset not installed")
def test_anchor1_whole_body_teleop_with_emr_bimanual_revo2() -> None:
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=12, fps=50.0)
    body_frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    hand_items, _ = _DEX_CLI.generate_synthetic_dexterous_stream(
        num_frames=motion.num_frames, fps=50.0, side="right", bimanual=True
    )

    sparse = Anchor1SparseTeleop.from_motion(motion, fps=50.0, denoise="kalman")
    wb = Anchor1WholeBodyTeleop(sparse, enable_hands=True)
    wb.warmup()
    wb.reset()

    packets: list[bytes] = []
    for idx, (bf, hmap) in enumerate(zip(body_frames, hand_items, strict=True)):
        res = wb.step(bf, right_hand=hmap["right"], left_hand=hmap["left"], dt=0.02, sample_time=0.02 * idx)
        assert res.left_hand_revo2 is not None and res.right_hand_revo2 is not None
        assert res.left_hand_revo2.shape == (6,) and res.right_hand_revo2.shape == (6,)
        assert np.all((res.left_hand_revo2 >= 0.0) & (res.left_hand_revo2 <= 1.0))
        assert np.all((res.right_hand_revo2 >= 0.0) & (res.right_hand_revo2 <= 1.0))
        if res.packet is not None:
            packets.append(res.packet)

    assert len(packets) == motion.num_frames - (ANCHOR1_WINDOW_FRAMES - 1)
    parsed = unpack_anchor1_v5_window(packets[-1])
    assert parsed["sparse_position"].shape == (5, 5, 3)
    assert parsed["sparse_orientation"].shape == (5, 5, 4)
    assert parsed["left_hand_revo2"].shape == (5, 6)
    assert parsed["right_hand_revo2"].shape == (5, 6)
    assert np.all((parsed["left_hand_revo2"] >= 0.0) & (parsed["left_hand_revo2"] <= 1.0))
    assert np.all((parsed["right_hand_revo2"] >= 0.0) & (parsed["right_hand_revo2"] <= 1.0))


@pytest.mark.skipif(not _HAS_REVO2, reason="BrainCo Revo2 robot asset not installed")
def test_anchor1_dual_thread_with_real_bimanual_revo2() -> None:
    import time

    from emr.tasks.teleop import HandTeleopFrame

    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=12, fps=50.0)
    body_frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    hand_items, _ = _DEX_CLI.generate_synthetic_dexterous_stream(
        num_frames=motion.num_frames, fps=50.0, side="right", bimanual=True
    )
    collapsed_r = HandTeleopFrame(side="right", keypoints=np.zeros((21, 3), dtype=np.float64))
    collapsed_l = HandTeleopFrame(side="left", keypoints=np.zeros((21, 3), dtype=np.float64))

    sparse = Anchor1SparseTeleop.from_motion(motion, fps=50.0, denoise="kalman")
    with Anchor1WholeBodyTeleop(sparse, enable_hands=True, async_hands=True) as wb:
        wb.warmup()
        wb.reset()
        packets: list[bytes] = []
        for idx, (bf, hmap) in enumerate(zip(body_frames, hand_items, strict=True)):
            # Inject a dropped/collapsed hand tracker frame mid-stream; body must keep streaming cleanly.
            if idx == 6:
                res = wb.step(bf, right_hand=collapsed_r, left_hand=collapsed_l, dt=0.02, sample_time=0.02 * idx)
            else:
                res = wb.step(bf, right_hand=hmap["right"], left_hand=hmap["left"], dt=0.02, sample_time=0.02 * idx)
            wb.flush_hands(timeout_s=2.0)
            if res.packet is not None:
                packets.append(res.packet)
            time.sleep(0.001)
        diag = wb.hand_diagnostics()
        assert diag["mode"] == "async"
        assert diag["drop_count"] == 1
        assert diag["solve_count"] == motion.num_frames - 1
        assert len(packets) == motion.num_frames - (ANCHOR1_WINDOW_FRAMES - 1)
        parsed = unpack_anchor1_v5_window(packets[-1])
        assert parsed["left_hand_revo2"].shape == (5, 6) and parsed["right_hand_revo2"].shape == (5, 6)
        assert float(np.max(parsed["right_hand_revo2"])) > 0.0


# --------------------------------------------------------------------------- unknown-skeleton & sim-deploy tests


def test_unknown_skeleton_presets_joint_map_and_world_axes() -> None:
    from emr.geometry.so3 import matrix_to_quat, quat_mul
    from emr.tasks.teleop.anchor1 import (
        ANCHOR1_H_PRIME_LINKS,
        ANCHOR1_JOINT_PRESETS,
        Anchor1SparseMapper,
        calibrate_anchor1_from_frames,
        detect_world_up_transform,
        validate_right_handed_rotations,
    )
    from emr.tasks.teleop.types import Pose

    # Reject left-handed coordinate systems explicitly.
    bad_mat = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="left-handed"):
        validate_right_handed_rotations(bad_mat)
    validate_right_handed_rotations(np.eye(3))

    # Build a synthetic moving motion (SMPL-X) and convert it to Y-up + custom Xsens joint names.
    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=30, fps=50.0)
    base_frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    ref_cfg = calibrate_anchor1_from_frames(base_frames, human_model=motion.human_model)

    # Right-handed rotation Z-up -> Y-up: +Z -> +Y, +X -> +Z, +Y -> +X
    rot_z_to_y = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    q_z_to_y = np.asarray(matrix_to_quat(rot_z_to_y), dtype=np.float64)

    smplx_preset = ANCHOR1_JOINT_PRESETS["smplx"]
    xsens_preset = ANCHOR1_JOINT_PRESETS["xsens"]
    custom_map = {soma: f"custom_{soma}" for soma in ANCHOR1_H_PRIME_LINKS}

    xsens_yup_frames: list[FullBodyFrame] = []
    custom_frames: list[FullBodyFrame] = []
    for fb in base_frames:
        xsens_j: dict[str, Pose] = {}
        custom_j: dict[str, Pose] = {}
        for soma in ANCHOR1_H_PRIME_LINKS:
            p = fb.joints[smplx_preset[soma]]
            pos_y = rot_z_to_y @ p.pos
            q_y = np.asarray(quat_mul(q_z_to_y, p.quat_wxyz), dtype=np.float64)
            xsens_j[xsens_preset[soma]] = Pose(pos_y, q_y)
            custom_j[custom_map[soma]] = Pose(p.pos.copy(), p.quat_wxyz.copy())
        xsens_yup_frames.append(FullBodyFrame(joints=xsens_j, timestamp=fb.timestamp))
        custom_frames.append(FullBodyFrame(joints=custom_j, timestamp=fb.timestamp))

    # Auto-detect Y-up transform directly
    rot_back, _, up_axis = detect_world_up_transform(np.array([[0.0, 0.9, 0.0], [0.0, 0.88, 0.0]]))
    assert up_axis == "+y"
    assert float(np.linalg.det(rot_back)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(rot_back @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-6)

    # Auto-detect Xsens preset + Y-up normalization matches Z-up SOMA calibration closely
    cfg_xsens = calibrate_anchor1_from_frames(xsens_yup_frames)
    assert cfg_xsens["source_skeleton"]["source_up_axis"] == "+y"
    assert abs(cfg_xsens["root_scale"] - ref_cfg["root_scale"]) / ref_cfg["root_scale"] < 0.01
    for seg in ("LeftForeArm", "LeftHand", "LeftShin", "LeftFoot"):
        assert abs(cfg_xsens["joint_scales"][seg] - ref_cfg["joint_scales"][seg]) / ref_cfg["joint_scales"][seg] < 0.01

    # Custom joint_map calibration + live mapping
    cfg_custom = calibrate_anchor1_from_frames(custom_frames, joint_map=custom_map)
    mapper_custom = Anchor1SparseMapper(cfg_custom)
    hp_pos, hp_quat = mapper_custom.map_full_body_frame(custom_frames[5])
    assert hp_pos.shape == (14, 3) and hp_quat.shape == (14, 4)
    assert np.isfinite(hp_pos).all() and np.isfinite(hp_quat).all()


def test_anchor1_mount_offset_calibration_zero_relative_rot_error() -> None:
    from emr.geometry.so3 import quat_exp, quat_mul
    from emr.tasks.teleop.anchor1 import (
        ANCHOR1_G1_REFERENCE_QUATS_WXYZ,
        ANCHOR1_VR5_LINKS,
        calibrate_anchor1_mount_offsets,
    )

    rng = np.random.default_rng(7)
    for pose_kind in ("n_pose", "forward_reach_palms_down", "t_pose"):
        # Arbitrary 5 strap mounting rotations + random operator world yaw (37 deg)
        strap_errs = np.stack([np.asarray(quat_exp(rng.uniform(-1.0, 1.0, size=3))) for _ in range(5)], axis=0)
        yaw = 0.65
        q_yaw = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)

        g1_ref = np.stack([ANCHOR1_G1_REFERENCE_QUATS_WXYZ[pose_kind][nm] for nm in ANCHOR1_VR5_LINKS], axis=0)
        # Simulated measured tracker orientations: q_meas = q_yaw * q_g1_ref * strap_err
        q_meas = np.stack(
            [np.asarray(quat_mul(quat_mul(q_yaw, g1_ref[i]), strap_errs[i])) for i in range(5)], axis=0
        )
        # Build operator VR-5 positions rotated by yaw so heading yaw is inferred positionally (strap-invariant!).
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        base_vr5 = np.array(
            [[0.0, 0.0, 0.9], [0.3, 0.25, 1.1], [0.3, -0.25, 1.1], [0.0, 0.12, 0.05], [0.0, -0.12, 0.05]]
        )
        vr5_pos = np.repeat((base_vr5 @ rz.T)[None, :, :], 10, axis=0)
        offsets = calibrate_anchor1_mount_offsets(
            np.repeat(q_meas[None, :, :], 10, axis=0), vr5_pos=vr5_pos, reference_pose=pose_kind
        )
        # Verify q_meas * offsets == q_yaw * g1_ref (0.000 deg relative orientation error!)
        for i in range(5):
            aligned = np.asarray(quat_mul(q_meas[i], offsets[i]), dtype=np.float64)
            expected = np.asarray(quat_mul(q_yaw, g1_ref[i]), dtype=np.float64)
            dot = abs(float(np.dot(aligned, expected)))
            assert dot > 1.0 - 1e-10, f"pose={pose_kind}, link={i}, dot={dot}"


def test_anchor1_l2_position_only_calibration_multi_stature() -> None:
    from emr.tasks.teleop.anchor1 import (
        ANCHOR1_H_PRIME_LINKS,
        ANCHOR1_JOINT_PRESETS,
        calibrate_anchor1_from_motion,
        calibrate_anchor1_from_positions,
        calibrate_anchor1_operator,
    )

    motion = _LOCO_CLI.generate_synthetic_locomotion_motion(num_frames=40, fps=50.0)
    oracle = calibrate_anchor1_from_motion(motion)
    smplx_tbl = ANCHOR1_JOINT_PRESETS["smplx"]
    idx_14 = [motion.index(smplx_tbl[nm]) for nm in ANCHOR1_H_PRIME_LINKS]
    pos_14 = motion.positions[:, idx_14, :]

    for scale in (0.85, 1.0, 1.17):
        cfg, report = calibrate_anchor1_operator(pos_14 * scale)
        assert report.level == "L2_positions"
        assert report.source_up_axis == "+z"
        expected_root = oracle["root_scale"] / scale
        assert abs(cfg["root_scale"] - expected_root) / expected_root < 0.03
        for seg in ("LeftForeArm", "LeftHand", "LeftShin", "LeftFoot"):
            exp_seg = oracle["joint_scales"][seg] / scale
            assert abs(cfg["joint_scales"][seg] - exp_seg) / exp_seg < 0.02

    # Dict-frame L2 input with Y-up axis normalization
    rot_z_to_y = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    pos_y_dicts = [
        {nm: rot_z_to_y @ pos_14[t, i] for i, nm in enumerate(ANCHOR1_H_PRIME_LINKS)} for t in range(len(pos_14))
    ]
    cfg_y = calibrate_anchor1_from_positions(pos_y_dicts)
    assert cfg_y["source_skeleton"]["source_up_axis"] == "+y"
    assert abs(cfg_y["root_scale"] - oracle["root_scale"]) / oracle["root_scale"] < 0.03


def test_anchor1_l3_vr5_calibrator_observability_gate_and_mapper(tmp_path: Path) -> None:
    from emr.tasks.teleop.anchor1 import (
        Anchor1SparseTeleop,
        Anchor1VR5Calibrator,
        Anchor1VR5Mapper,
        calibrate_anchor1_operator,
        save_anchor1_scaler_json,
    )
    from emr.tasks.teleop.types import Anchor5Frame

    def make_vr5_clip(pelvis_h: float, arm_len: float, *, extend_arms: bool) -> list[Anchor5Frame]:
        sh_y = 0.17 * pelvis_h
        sh_z = 0.45 * pelvis_h
        frames: list[Anchor5Frame] = []
        n = 80
        q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (5, 1))
        for t in range(n):
            ang = 2.0 * np.pi * t / float(n)
            hips = np.array([0.05 * np.sin(ang), 0.0, pelvis_h], dtype=np.float64)
            lf = np.array([0.0, 0.12 * pelvis_h, 0.05], dtype=np.float64)
            rf = np.array([0.0, -0.12 * pelvis_h, 0.05], dtype=np.float64)
            if extend_arms:
                # Sweep arms across lateral/forward/overhead outer reach envelope
                ext = 0.85 + 0.15 * np.sin(2.0 * ang)
                dir_l = np.array([0.55 * np.sin(ang), 0.85 * np.cos(0.5 * ang) + 0.35, 0.45 * np.cos(ang)])
                dir_l /= np.linalg.norm(dir_l)
                dir_r = np.array([0.55 * np.sin(ang), -(0.85 * np.cos(0.5 * ang) + 0.35), 0.45 * np.cos(ang)])
                dir_r /= np.linalg.norm(dir_r)
                lh = hips + np.array([0.0, +sh_y, sh_z]) + (arm_len * ext) * dir_l
                rh = hips + np.array([0.0, -sh_y, sh_z]) + (arm_len * ext) * dir_r
            else:
                # Arms held tightly near chest (fails arm-extension observability!)
                lh = hips + np.array([0.15, +0.12 * pelvis_h, sh_z - 0.15])
                rh = hips + np.array([0.15, -0.12 * pelvis_h, sh_z - 0.15])
            pts = np.stack([hips, lh, rh, lf, rf], axis=0)
            frames.append(Anchor5Frame.from_vr5_arrays(pts, q_id, timestamp=t * 0.02))
        return frames

    # 1. Under-excited arms must be flagged by observability gate (and raise when strict).
    narrow_frames = make_vr5_clip(0.92, 0.56, extend_arms=False)
    cfg_narrow, rep_narrow = calibrate_anchor1_operator(narrow_frames)
    assert rep_narrow.level == "L3_vr5"
    assert not rep_narrow.observability_ok
    assert rep_narrow.warnings
    with pytest.raises(ValueError, match="observability"):
        Anchor1VR5Calibrator(strict_observability=True).calibrate(narrow_frames)

    # 2. Properly excited 145 cm and 199 cm actors calibrate accurately & round-trip through scaler JSON + Teleop.
    for pelvis_h, arm_len in ((0.76, 0.44), (1.06, 0.62)):
        wide_frames = make_vr5_clip(pelvis_h, arm_len, extend_arms=True)
        cfg, rep = calibrate_anchor1_operator(wide_frames, strict_observability=True)
        assert rep.level == "L3_vr5" and rep.observability_ok
        assert abs(cfg["pelvis_height_m"] - pelvis_h) / pelvis_h < 0.03
        assert abs(cfg["arm_length_m"] - arm_len) / arm_len < 0.06

        json_path = save_anchor1_scaler_json(cfg, tmp_path / f"vr5_{int(pelvis_h * 100)}.json")
        teleop = Anchor1SparseTeleop.from_scaler_json(json_path, fps=50.0)
        assert isinstance(teleop.mapper, Anchor1VR5Mapper)

        # Workspace clamp: extreme 3 m wrist reach is clamped within max_arm_reach_m
        extreme = Anchor5Frame.from_vr5_arrays(
            np.array(
                [
                    [0.0, 0.0, pelvis_h],
                    [3.0, 0.5, pelvis_h + 0.4],
                    [3.0, -0.5, pelvis_h + 0.4],
                    [0.0, 0.1, 0.05],
                    [0.0, -0.1, 0.05],
                ]
            ),
            np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1)),
            timestamp=0.0,
        )
        vr5_p, vr5_q = teleop.mapper.map_anchor5_frame(extreme)
        assert vr5_p.shape == (5, 3) and vr5_q.shape == (5, 4)
        assert float(np.linalg.norm(vr5_p[1] - vr5_p[0])) < 1.0


def test_anchor1_zmq_subscriber_latest_drain_and_age() -> None:
    from emr.tasks.teleop.anchor1 import Anchor1ZMQPublisher, Anchor1ZMQSubscriber

    queue: list[bytes] = []

    class _MockSocket:
        def send(self, payload: bytes) -> None:
            queue.append(payload)

        def recv(self) -> bytes:
            if not queue:
                raise BlockingIOError
            return queue.pop(0)

    sock = _MockSocket()
    pub = Anchor1ZMQPublisher(socket=sock, topic="pose")
    sub = Anchor1ZMQSubscriber(socket=sock, topic="pose")

    pos = np.zeros((5, 5, 3), dtype=np.float32)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 5, 1))
    lh = np.full((5, 6), 0.25, dtype=np.float32)
    rh = np.full((5, 6), 0.75, dtype=np.float32)

    for k in range(3):
        pub.send(pos + float(k), quat, np.arange(k, k + 5, dtype=np.int64), left_hand_revo2=lh, right_hand_revo2=rh)

    assert sub.age_s(now=10.0) == float("inf")
    latest = sub.recv_latest(now=10.0)
    assert latest is not None
    assert sub.packet_count == 3
    assert sub.dropped_stale_count == 2
    assert latest["frame_index"].tolist() == [2, 3, 4, 5, 6]
    np.testing.assert_allclose(latest["sparse_position"], pos + 2.0)
    np.testing.assert_allclose(latest["left_hand_revo2"], lh)
    np.testing.assert_allclose(latest["right_hand_revo2"], rh)
    assert sub.recv_latest(now=10.05) is None
    assert sub.age_s(now=10.12) == pytest.approx(0.12, abs=1e-9)


def test_anchor1_robot_fk_and_policy_runtime_managed_watchdog() -> None:
    from emr.tasks.teleop.anchor1 import (
        ANCHOR1_G1_DEFAULT_ANGLES,
        ANCHOR1_G1_JOINT_NAMES,
        Anchor1PolicyRuntime,
        Anchor1RobotFK,
    )

    # Minimal 30-body valid G1 kinematic tree XML (29 hinge joints + pelvis root) for asset-free CI.
    body_names = [
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
        "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link",
        "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "torso_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link",
        "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link", "right_elbow_link",
        "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
    ]
    children_xml = "".join(
        f'<body name="{bn}" pos="0 0 {0.02 * (i + 1):.3f}" quat="1 0 0 0">'
        f'<joint name="{ANCHOR1_G1_JOINT_NAMES[i]}" axis="0 1 0"/></body>'
        for i, bn in enumerate(body_names)
    )
    xml_str = (
        '<mujoco><worldbody><body name="pelvis" pos="0 0 0.793" quat="1 0 0 0">'
        f"{children_xml}</body></worldbody></mujoco>"
    )
    fk = Anchor1RobotFK.from_xml_string(xml_str)
    assert len(fk.names) == 30 and len(fk.vr5_indices) == 5

    enc_shapes: list[tuple[int, ...]] = []
    dec_shapes: list[tuple[int, ...]] = []

    def mock_enc(x: np.ndarray) -> np.ndarray:
        enc_shapes.append(x.shape)
        assert np.isfinite(x).all()
        return np.zeros(64, dtype=np.float32)

    def mock_dec(x: np.ndarray) -> np.ndarray:
        dec_shapes.append(x.shape)
        assert np.isfinite(x).all()
        return np.full(29, 0.5, dtype=np.float32)

    for ref_frame in ("global", "relocate"):
        rt = Anchor1PolicyRuntime(
            reference_frame=ref_frame,
            blend_in_ticks=3,
            source_timeout_s=0.25,
            fk=fk,
            encoder_fn=mock_enc,
            decoder_fn=mock_dec,
        )
        root_p = np.array([0.0, 0.0, 0.793])
        root_q = np.array([1.0, 0.0, 0.0, 0.0])
        ang_v = np.zeros(3)
        q = ANCHOR1_G1_DEFAULT_ANGLES.copy()
        dq = np.zeros(29)

        # 1) No live packet -> STAND_HOLD
        r0 = rt.step_managed(root_p, root_q, ang_v, q, dq, packet=None, now_s=1.00)
        assert r0["lifecycle_state"] == "STAND_HOLD"
        assert r0["sparse_obs"].shape == (324,)
        assert r0["q_target"].shape == (29,)

        # 2) Valid packet arrives -> BLEND_IN for 3 ticks -> TELEOP
        pkt = {
            "sparse_position": np.zeros((5, 5, 3), dtype=np.float32),
            "sparse_orientation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 5, 1)),
        }
        r1 = rt.step_managed(root_p, root_q, ang_v, q, dq, packet=pkt, now_s=1.02)
        assert r1["lifecycle_state"] == "BLEND_IN"
        r2 = rt.step_managed(root_p, root_q, ang_v, q, dq, packet=pkt, now_s=1.04)
        assert r2["lifecycle_state"] == "BLEND_IN"
        r3 = rt.step_managed(root_p, root_q, ang_v, q, dq, packet=pkt, now_s=1.06)
        assert r3["lifecycle_state"] == "TELEOP"

        # 3) Source stalls > source_timeout_s -> automatic STAND_HOLD fallback
        r4 = rt.step_managed(root_p, root_q, ang_v, q, dq, packet=None, now_s=1.40)
        assert r4["lifecycle_state"] == "STAND_HOLD"

    assert all(s == (1, 327) for s in enc_shapes)
    assert all(s == (1, 1319) for s in dec_shapes)


def test_anchor1_new_cli_help_and_calibrate_synthetic(tmp_path: Path) -> None:
    import subprocess
    import sys

    from emr import paths

    for rel in (
        "scripts/setup/fetch_anchor1.py",
        "scripts/teleop/calibrate_operator.py",
        "scripts/teleop/anchor1_sim.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(paths.REPO_ROOT / rel), "--help"],
            cwd=paths.REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{rel} --help failed: {proc.stderr}"

    out_json = tmp_path / "operator_scaler.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(paths.REPO_ROOT / "scripts/teleop/calibrate_operator.py"),
            "--synthetic",
            "--mode",
            "l2",
            "--y-up",
            "--scale-height",
            "1.12",
            "--out",
            str(out_json),
        ],
        cwd=paths.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    loaded = load_anchor1_scaler_json(out_json)
    assert loaded["source_skeleton"]["calibration_level"] == "L2_positions"
    assert loaded["source_skeleton"]["source_up_axis"] == "+y"


def test_anchor1_package_lazy_imports() -> None:
    import subprocess
    import sys

    code = (
        "import sys, emr.tasks.teleop, emr.tasks.teleop.anchor1; "
        "heavy = [m for m in ('torch', 'jax', 'zmq', 'onnxruntime', 'mujoco') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"anchor1 pulled in heavy optional dependencies on import: {out}"


