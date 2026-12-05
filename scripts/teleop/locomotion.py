"""Streaming humanoid locomotion teleoperation CLI and replay benchmark.

Streams human body motion frame-by-frame through
:class:`extreme_motion_retargeting.tasks.teleop.LocomotionTeleopRetargeter` in either ``full``
(whole-body joint poses) or ``five_point`` (hands, feet, chest, pelvis rotation, with optional
``--omit-root-pos`` pelvis position inference) mode.

Writes ``<out-dir>/<clip>.npz`` (:class:`~extreme_motion_retargeting.tasks.locomotion.LocomotionResult`,
compatible with ``scripts/visualize/locomotion.py`` and ``scripts/eval/locomotion.py``) and
``<out-dir>/summary.json`` containing :class:`~extreme_motion_retargeting.tasks.teleop.LatencyStats`
and end-effector tracking accuracy.

Examples::

    uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode full
    uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos
    uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --compare-offline
    uv run python scripts/teleop/locomotion.py --robot booster_k1 --motion lafan1_smplx/walk1_subject1.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
from extreme_motion_retargeting.tasks.teleop import (
    SHIPPED_LOCOMOTION_ROBOTS,
    CalibrationData,
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    LatencyStats,
    LocomotionStepResult,
    LocomotionTeleopConfig,
    TeleopFrameSpec,
    classify_frame_role,
)

_SYNTHETIC_SMPLX_JOINTS: tuple[tuple[str, int, tuple[float, float, float]], ...] = (
    ("pelvis", -1, (0.0, 0.92, 0.0)),
    ("spine1", 0, (0.0, 1.04, 0.0)),
    ("spine2", 1, (0.0, 1.15, 0.0)),
    ("spine3", 2, (0.0, 1.26, 0.0)),
    ("neck", 3, (0.0, 1.42, 0.0)),
    ("head", 4, (0.0, 1.52, 0.0)),
    ("left_hip", 0, (0.09, 0.86, 0.0)),
    ("left_knee", 6, (0.09, 0.48, 0.0)),
    ("left_ankle", 7, (0.09, 0.08, 0.0)),
    ("left_foot", 8, (0.09, 0.03, 0.12)),
    ("right_hip", 0, (-0.09, 0.86, 0.0)),
    ("right_knee", 10, (-0.09, 0.48, 0.0)),
    ("right_ankle", 11, (-0.09, 0.08, 0.0)),
    ("right_foot", 12, (-0.09, 0.03, 0.12)),
    ("left_shoulder", 3, (0.18, 1.34, 0.0)),
    ("left_elbow", 14, (0.44, 1.34, 0.0)),
    ("left_wrist", 15, (0.68, 1.34, 0.0)),
    ("right_shoulder", 3, (-0.18, 1.34, 0.0)),
    ("right_elbow", 17, (-0.44, 1.34, 0.0)),
    ("right_wrist", 18, (-0.68, 1.34, 0.0)),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=SHIPPED_LOCOMOTION_ROBOTS, default="unitree_g1", help="target humanoid robot")
    ap.add_argument("--mode", choices=("full", "five_point", "four_point"), default="full", help="streaming tracker input mode")
    ap.add_argument(
        "--omit-root-pos",
        action="store_true",
        help="in five_point or four_point mode, set root_pos=None to exercise causal pelvis inference",
    )

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--motion", default=None, help="motion file (.npz) or HumanMotion archive")
    src.add_argument("--grab", default=None, help="GRAB sequence id, e.g. s1/apple_lift")
    src.add_argument("--lafan1", default=None, help="LAFAN1 clip name under data/datasets/locomotion/")
    src.add_argument(
        "--synthetic",
        action="store_true",
        help="use deterministic built-in standing + squat + reach + twist HumanMotion",
    )

    ap.add_argument("--grab-root", default=None, help="GRAB dataset root (default $EMR_GRAB_DIR)")
    ap.add_argument("--body-models", default=None, help="SMPL-X model root (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument("--ee-pos-weight", type=float, default=None, help="override hand/foot position task weight")
    ap.add_argument("--ee-rot-weight", type=float, default=None, help="override hand/foot orientation task weight")
    ap.add_argument("--substeps", type=int, default=None, help="override inner QP substeps per frame")
    ap.add_argument("--gain", type=float, default=None, help="override differential IK task gain")
    ap.add_argument("--fps", type=float, default=None, help="override streaming frame rate (Hz)")
    ap.add_argument("--max-frames", type=int, default=None, help="limit stream to first N frames")
    ap.add_argument(
        "--self-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable capsule self-collision avoidance (default: on)",
    )
    ap.add_argument("--no-floor", action="store_true", help="disable floor penetration constraint")
    ap.add_argument(
        "--compare-offline",
        action="store_true",
        help="compare LocomotionTeleopConfig against standard offline LocomotionConfig weights",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="output directory for .npz and summary.json")

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.omit_root_pos and args.mode not in ("five_point", "four_point"):
        ap.error("--omit-root-pos requires --mode five_point or four_point")
    if args.max_frames is not None and args.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    if args.fps is not None and (args.fps <= 0.0 or not math.isfinite(args.fps)):
        ap.error("--fps must be finite and > 0")
    if args.substeps is not None and args.substeps < 1:
        ap.error("--substeps must be >= 1")
    return args


def generate_synthetic_locomotion_motion(num_frames: int = 60, fps: float = 60.0) -> HumanMotion:
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")

    joint_names = tuple(item[0] for item in _SYNTHETIC_SMPLX_JOINTS)
    parents = np.array([item[1] for item in _SYNTHETIC_SMPLX_JOINTS], dtype=np.int64)
    rest = np.array([item[2] for item in _SYNTHETIC_SMPLX_JOINTS], dtype=np.float64)
    idx = {name: i for i, name in enumerate(joint_names)}
    n_joints = len(joint_names)

    local_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (num_frames, n_joints, 3, 3)).copy()
    denom = max(num_frames - 1, 1)
    phase = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    envelope = np.sin(np.pi * phase) ** 2
    wave = np.sin(2.0 * np.pi * phase) * envelope

    squat_angle = 0.42 * envelope
    torso_yaw = 0.24 * wave
    torso_pitch = 0.14 * envelope

    for t in range(num_frames):
        s_ang = float(squat_angle[t])
        yaw = float(torso_yaw[t])
        pitch = float(torso_pitch[t])
        env = float(envelope[t])
        wv = float(wave[t])

        local_rot[t, idx["pelvis"]] = Rotation.from_euler("yx", [0.35 * yaw, 0.15 * pitch]).as_matrix()
        local_rot[t, idx["spine1"]] = Rotation.from_euler("yx", [0.35 * yaw, 0.45 * pitch]).as_matrix()
        local_rot[t, idx["spine3"]] = Rotation.from_euler("yx", [0.30 * yaw, 0.40 * pitch]).as_matrix()

        hip_rot = Rotation.from_euler("x", -s_ang - 0.15 * pitch).as_matrix()
        knee_rot = Rotation.from_euler("x", 2.0 * s_ang).as_matrix()
        ankle_rot = Rotation.from_euler("x", -s_ang + 0.15 * pitch).as_matrix()
        for side in ("left", "right"):
            local_rot[t, idx[f"{side}_hip"]] = hip_rot
            local_rot[t, idx[f"{side}_knee"]] = knee_rot
            local_rot[t, idx[f"{side}_ankle"]] = ankle_rot

        local_rot[t, idx["left_shoulder"]] = Rotation.from_euler(
            "zyx", [-1.05 + 0.55 * env, 0.45 * env + 0.20 * wv, -0.25 * env]
        ).as_matrix()
        local_rot[t, idx["left_elbow"]] = Rotation.from_euler("y", -0.35 - 0.75 * env).as_matrix()
        local_rot[t, idx["left_wrist"]] = Rotation.from_euler("xyz", [0.35 * wv, -0.25 * env, 0.20 * wv]).as_matrix()

        local_rot[t, idx["right_shoulder"]] = Rotation.from_euler(
            "zyx", [1.05 - 0.50 * env, -0.40 * env + 0.20 * wv, -0.25 * env]
        ).as_matrix()
        local_rot[t, idx["right_elbow"]] = Rotation.from_euler("y", 0.35 + 0.70 * env).as_matrix()
        local_rot[t, idx["right_wrist"]] = Rotation.from_euler("xyz", [-0.30 * wv, 0.25 * env, -0.20 * wv]).as_matrix()

    rot_can = np.empty_like(local_rot)
    pos_can = np.empty((num_frames, n_joints, 3), dtype=np.float64)
    for j in range(n_joints):
        p = int(parents[j])
        if p < 0:
            rot_can[:, j] = local_rot[:, j]
            pos_can[:, j] = rest[j]
        else:
            rot_can[:, j] = rot_can[:, p] @ local_rot[:, j]
            pos_can[:, j] = pos_can[:, p] + np.einsum("tij,j->ti", rot_can[:, p], rest[j] - rest[p])

    ankle_mid_rest = 0.5 * (rest[idx["left_ankle"]] + rest[idx["right_ankle"]])
    ankle_mid_cur = 0.5 * (pos_can[:, idx["left_ankle"]] + pos_can[:, idx["right_ankle"]])
    pos_can += (ankle_mid_rest[None, :] - ankle_mid_cur)[:, None, :]
    min_ankle_y = np.minimum(pos_can[:, idx["left_ankle"], 1], pos_can[:, idx["right_ankle"], 1])
    pos_can[:, :, 1] += (rest[idx["left_ankle"], 1] - min_ankle_y)[:, None]

    pos_world = np.einsum("ij,tkj->tki", SMPLX_TO_WORLD, pos_can)
    rot_world = np.einsum("ij,tkjl->tkil", SMPLX_TO_WORLD, rot_can)
    meta = {"dataset": "synthetic", "clip": "standing_squat_reach_twist", "frames": [0, int(num_frames), 1]}
    if denom == 0:
        meta["single_frame"] = True
    return HumanMotion(
        human_model="smplx",
        fps=float(fps),
        joint_names=joint_names,
        parents=parents,
        positions=pos_world,
        rotations=rot_world,
        rest_positions=rest,
        rest_up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        rest_ground=0.0,
        floor_z=0.0,
        meta=meta,
    )


def _resolve_motion_file(spec: str) -> Path:
    candidates = [Path(spec), paths.resolve_repo_path(spec), paths.resolve_data_path(spec)]
    if not spec.endswith(".npz"):
        candidates.extend(
            [
                Path(f"{spec}.npz"),
                paths.resolve_repo_path(f"{spec}.npz"),
                paths.resolve_data_path(f"{spec}.npz"),
            ]
        )
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise SystemExit(f"motion file not found: {spec}")
    return found


def _load_human_motion_archive(path: Path) -> HumanMotion | None:
    with np.load(path, allow_pickle=False) as archive:
        required = {"human_model", "fps", "joint_names", "parents", "positions", "rotations", "rest_positions"}
        if not required.issubset(archive.files):
            return None
        rest_up = np.asarray(archive["rest_up"], dtype=np.float64) if "rest_up" in archive.files else np.array([0.0, 1.0, 0.0])
        rest_ground = float(archive["rest_ground"]) if "rest_ground" in archive.files else 0.0
        floor_z = float(archive["floor_z"]) if "floor_z" in archive.files else 0.0
        meta = json.loads(str(archive["meta_json"])) if "meta_json" in archive.files else {"source": path.name}
        return HumanMotion(
            human_model=str(archive["human_model"]),
            fps=float(archive["fps"]),
            joint_names=tuple(str(n) for n in archive["joint_names"]),
            parents=np.asarray(archive["parents"], dtype=np.int64),
            positions=np.asarray(archive["positions"], dtype=np.float64),
            rotations=np.asarray(archive["rotations"], dtype=np.float64),
            rest_positions=np.asarray(archive["rest_positions"], dtype=np.float64),
            rest_up=rest_up,
            rest_ground=rest_ground,
            floor_z=floor_z,
            meta=meta,
        )


def load_input_motion(args: argparse.Namespace) -> tuple[HumanMotion, str]:
    if args.synthetic:
        n_frames = args.max_frames if args.max_frames is not None else 60
        fps = args.fps if args.fps is not None else 60.0
        return generate_synthetic_locomotion_motion(num_frames=n_frames, fps=fps), "synthetic"

    if args.grab is not None:
        from extreme_motion_retargeting.datasets.grab import load_grab_body

        target_fps = args.fps if args.fps is not None else 30.0
        motion = load_grab_body(args.grab, args.grab_root, target_fps=target_fps, model_dir=args.body_models)
        clip_name = "grab_" + args.grab.replace("/", "_").removesuffix(".npz")
    elif args.lafan1 is not None:
        from extreme_motion_retargeting.human.soma import load_motion_npz

        stem = args.lafan1.removesuffix(".npz")
        rel_candidates = [
            f"lafan1_soma/{stem}.npz",
            f"lafan1_smplx/{stem}.npz",
            args.lafan1,
        ]
        resolved = next(
            (paths.resolve_data_path(rc) for rc in rel_candidates if paths.resolve_data_path(rc).is_file()),
            None,
        )
        if resolved is None:
            raise SystemExit(f"LAFAN1 clip not found under data/: {args.lafan1}")
        motion = load_motion_npz(resolved, model_dir=args.body_models)
        clip_name = resolved.stem
    else:
        resolved = _resolve_motion_file(args.motion)
        archived = _load_human_motion_archive(resolved)
        if archived is not None:
            motion = archived
        else:
            from extreme_motion_retargeting.human.soma import load_motion_npz

            motion = load_motion_npz(resolved, model_dir=args.body_models)
        clip_name = resolved.stem

    if args.max_frames is not None:
        motion = motion.slice(0, args.max_frames)
    if args.fps is not None and abs(float(motion.fps) - float(args.fps)) > 1e-9:
        motion = dataclasses.replace(motion, fps=float(args.fps))
    return motion, clip_name


def build_stream_frames(
    motion: HumanMotion,
    *,
    mode: str,
    omit_root_pos: bool,
) -> list[FullBodyFrame | FivePointFrame | FourPointFrame]:
    if mode == "full":
        return [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "four_point":
        # Pure 4-point teleop has no pelvis/chest tracker: hands and feet only.
        return [
            FourPointFrame.from_motion(motion, t, include_root_rot=False, include_root_pos=False)
            for t in range(motion.num_frames)
        ]
    return [
        FivePointFrame.from_motion(motion, t, include_root_pos=not omit_root_pos)
        for t in range(motion.num_frames)
    ]


def build_teleop_config(args: argparse.Namespace, human_model: str) -> LocomotionTeleopConfig:
    overrides: dict[str, Any] = {
        "self_collision": bool(args.self_collision),
        "floor_constraint": not bool(args.no_floor),
    }
    if args.ee_pos_weight is not None:
        overrides["ee_pos_weight"] = float(args.ee_pos_weight)
    if args.ee_rot_weight is not None:
        overrides["ee_rot_weight"] = float(args.ee_rot_weight)
    if args.substeps is not None:
        overrides["substeps"] = int(args.substeps)
    if args.gain is not None:
        overrides["gain"] = float(args.gain)
    if args.fps is not None:
        overrides["fps"] = float(args.fps)
    return LocomotionTeleopConfig.from_robot(
        args.robot,
        mode=args.mode,
        human_model=human_model,
        **overrides,
    )


def build_offline_weights_config(teleop_cfg: LocomotionTeleopConfig) -> LocomotionTeleopConfig:
    base = teleop_cfg.base_config
    frames: list[TeleopFrameSpec] = []
    has_hand = {"left_hand": False, "right_hand": False}
    by_link_rot_offset = {f.robot: f.rot_offset_wxyz for f in base.frames}
    for f in base.frames:
        role = classify_frame_role(f)
        if role in has_hand:
            has_hand[role] = True
        if teleop_cfg.mode == "five_point" and role == "limb":
            continue
        if teleop_cfg.mode == "four_point" and role in ("limb", "chest"):
            continue
        frames.append(
            TeleopFrameSpec(
                robot=f.robot,
                human=f.human,
                pos_weight=float(f.pos_weight),
                rot_weight=float(f.rot_weight),
                role=role,
                position=f.position,
                rot_offset_wxyz=f.rot_offset_wxyz,
                human_rot=f.human_rot,
            )
        )
    hand_human = {
        "left_hand": "LeftHand" if base.human_model == "soma" else "left_wrist",
        "right_hand": "RightHand" if base.human_model == "soma" else "right_wrist",
    }
    for side_role in ("left_hand", "right_hand"):
        if not has_hand[side_role]:
            ee = teleop_cfg.robot_config.end_effectors[side_role]
            link = teleop_cfg.robot_config.joint_to_child[ee.parent_joint]
            frames.append(
                TeleopFrameSpec(
                    robot=link,
                    human=hand_human[side_role],
                    pos_weight=10.0,
                    rot_weight=0.0,
                    role=side_role,
                    position="upper",
                    rot_offset_wxyz=by_link_rot_offset.get(link, (1.0, 0.0, 0.0, 0.0)),
                    local_offset=ee.offset,
                )
            )
    return teleop_cfg.replace(
        frames=tuple(frames),
        gain=float(base.gain),
        substeps=max(1, int(base.solver.steps_per_frame)),
        ee_pos_weight=10.0,
        ee_rot_weight=10.0,
        limb_rot_weight_scale=1.0,
        ee_damping_scale=1.0,
        limb_damping_scale=1.0,
        posture_weight=0.0,
        nullspace_posture=False,
        workspace_clamp=False,
        joint_accel_limit=None,
    )


def summarize_ee_errors(
    steps: Sequence[LocomotionStepResult],
    cfg: LocomotionTeleopConfig,
) -> dict[str, Any]:
    link_to_role = {f.robot: f.role for f in cfg.frames}
    hand_roles = {"left_hand", "right_hand"}
    foot_roles = {"left_foot", "right_foot"}

    pos_by_key: dict[str, list[float]] = {}
    rot_by_key: dict[str, list[float]] = {}
    hand_pos_mm: list[float] = []
    foot_pos_mm: list[float] = []
    all_pos_mm: list[float] = []
    hand_rot_deg: list[float] = []
    foot_rot_deg: list[float] = []
    all_rot_deg: list[float] = []

    for step in steps:
        for key, val_m in step.ee_pos_error_m.items():
            mm = float(val_m) * 1000.0
            pos_by_key.setdefault(key, []).append(mm)
            role = key if key in (hand_roles | foot_roles) else link_to_role.get(key)
            if role in hand_roles:
                hand_pos_mm.append(mm)
                all_pos_mm.append(mm)
            elif role in foot_roles:
                foot_pos_mm.append(mm)
                all_pos_mm.append(mm)
        for key, val_deg in step.ee_rot_error_deg.items():
            deg = float(val_deg)
            rot_by_key.setdefault(key, []).append(deg)
            role = key if key in (hand_roles | foot_roles) else link_to_role.get(key)
            if role in hand_roles:
                hand_rot_deg.append(deg)
                all_rot_deg.append(deg)
            elif role in foot_roles:
                foot_rot_deg.append(deg)
                all_rot_deg.append(deg)

    def _agg(values: Sequence[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        arr = np.asarray(values, dtype=np.float64)
        return float(arr.mean()), float(arr.max())

    hp_mean, hp_max = _agg(hand_pos_mm)
    fp_mean, fp_max = _agg(foot_pos_mm)
    ep_mean, ep_max = _agg(all_pos_mm if all_pos_mm else [v for vs in pos_by_key.values() for v in vs])
    hr_mean, hr_max = _agg(hand_rot_deg)
    fr_mean, fr_max = _agg(foot_rot_deg)
    er_mean, er_max = _agg(all_rot_deg if all_rot_deg else [v for vs in rot_by_key.values() for v in vs])

    per_target: dict[str, dict[str, float]] = {}
    for key in sorted(set(pos_by_key) | set(rot_by_key)):
        entry: dict[str, float] = {}
        if key in pos_by_key:
            pm, px = _agg(pos_by_key[key])
            entry["pos_mean_mm"] = pm
            entry["pos_max_mm"] = px
        if key in rot_by_key:
            rm, rx = _agg(rot_by_key[key])
            entry["rot_mean_deg"] = rm
            entry["rot_max_deg"] = rx
        per_target[key] = entry

    converged_rate = float(np.mean([bool(s.converged) for s in steps])) if steps else 1.0
    return {
        "hand_pos_mean_mm": hp_mean,
        "hand_pos_max_mm": hp_max,
        "foot_pos_mean_mm": fp_mean,
        "foot_pos_max_mm": fp_max,
        "ee_pos_mean_mm": ep_mean,
        "ee_pos_max_mm": ep_max,
        "hand_rot_mean_deg": hr_mean,
        "hand_rot_max_deg": hr_max,
        "foot_rot_mean_deg": fr_mean,
        "foot_rot_max_deg": fr_max,
        "ee_rot_mean_deg": er_mean,
        "ee_rot_max_deg": er_max,
        "converged_rate": converged_rate,
        "per_target": per_target,
    }


def _run_stream(
    cfg: LocomotionTeleopConfig,
    motion: HumanMotion,
    frames: Sequence[FullBodyFrame | FivePointFrame | FourPointFrame],
    *,
    omit_root_pos: bool,
    calibration: CalibrationData | None = None,
) -> tuple[np.ndarray, list[LocomotionStepResult], LatencyStats, CalibrationData]:
    from extreme_motion_retargeting.tasks.teleop import LocomotionTeleopRetargeter

    retargeter = LocomotionTeleopRetargeter(cfg.robot, config=cfg, calibration=calibration)
    if calibration is None:
        if omit_root_pos or cfg.mode == "four_point":
            cal = retargeter.calibrate_from_frame(frames[0], floor_z=float(motion.floor_z))
        else:
            cal = retargeter.calibrate_from_motion(motion)
    else:
        cal = calibration
    compile_s = float(retargeter.warmup())
    retargeter.reset()
    dt = 1.0 / float(motion.fps)
    steps = [retargeter.step(frame, dt=dt) for frame in frames]
    stats = retargeter.latency_stats()
    if stats.count != len(steps) or (stats.compile_s == 0.0 and compile_s > 0.0):
        stats = LatencyStats.from_samples_ms(
            [s.latency_ms for s in steps],
            compile_s=compile_s if stats.compile_s == 0.0 else stats.compile_s,
        )
    q = np.stack([s.q for s in steps], axis=0)
    return q, steps, stats, cal


def _format_comparison_table(
    teleop_ee: dict[str, Any],
    offline_ee: dict[str, Any],
    teleop_safety: dict[str, float],
    offline_safety: dict[str, float],
    latency: LatencyStats,
) -> str:
    rows = [
        ("Hand pos mean (mm)", f"{offline_ee['hand_pos_mean_mm']:.2f}", f"{teleop_ee['hand_pos_mean_mm']:.2f}"),
        ("Hand pos max (mm)", f"{offline_ee['hand_pos_max_mm']:.2f}", f"{teleop_ee['hand_pos_max_mm']:.2f}"),
        ("Foot pos mean (mm)", f"{offline_ee['foot_pos_mean_mm']:.2f}", f"{teleop_ee['foot_pos_mean_mm']:.2f}"),
        ("Foot pos max (mm)", f"{offline_ee['foot_pos_max_mm']:.2f}", f"{teleop_ee['foot_pos_max_mm']:.2f}"),
        ("Hand rot mean (deg)", f"{offline_ee['hand_rot_mean_deg']:.2f}", f"{teleop_ee['hand_rot_mean_deg']:.2f}"),
        ("Hand rot max (deg)", f"{offline_ee['hand_rot_max_deg']:.2f}", f"{teleop_ee['hand_rot_max_deg']:.2f}"),
        ("Foot rot mean (deg)", f"{offline_ee['foot_rot_mean_deg']:.2f}", f"{teleop_ee['foot_rot_mean_deg']:.2f}"),
        ("Foot rot max (deg)", f"{offline_ee['foot_rot_max_deg']:.2f}", f"{teleop_ee['foot_rot_max_deg']:.2f}"),
        (
            "Joint limit viol (rad)",
            f"{offline_safety.get('limit_violation_config', 0.0):.2e}",
            f"{teleop_safety.get('limit_violation_config', 0.0):.2e}",
        ),
        (
            "Min floor clearance (mm)",
            f"{offline_safety.get('sphere_bottom_min', 0.0) * 1000.0:.2f}",
            f"{teleop_safety.get('sphere_bottom_min', 0.0) * 1000.0:.2f}",
        ),
        (
            "Min self-coll clearance (mm)",
            f"{offline_safety.get('self_collision_min_dist', 0.0) * 1000.0:.2f}",
            f"{teleop_safety.get('self_collision_min_dist', 0.0) * 1000.0:.2f}",
        ),
        ("Streaming p50 / p95 (ms)", "n/a", f"{latency.p50_ms:.2f} / {latency.p95_ms:.2f}"),
        ("Streaming throughput (Hz)", "n/a", f"{latency.hz:.1f}"),
    ]
    lines = [
        f"{'Metric':<30s} {'Offline weights':>18s} {'Teleop config':>18s}",
        "-" * 68,
    ]
    for label, col_off, col_tel in rows:
        lines.append(f"{label:<30s} {col_off:>18s} {col_tel:>18s}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from extreme_motion_retargeting.solvers import configure_jax_env

    configure_jax_env()
    paths.use_relative_warning_paths()

    motion, clip_name = load_input_motion(args)
    frames = build_stream_frames(motion, mode=args.mode, omit_root_pos=args.omit_root_pos)
    cfg = build_teleop_config(args, motion.human_model)
    cfg = cfg.replace(fps=float(motion.fps))

    q, steps, stats, cal = _run_stream(cfg, motion, frames, omit_root_pos=args.omit_root_pos)
    ee_summary = summarize_ee_errors(steps, cfg)

    safety: dict[str, float] = {
        "frames": float(len(q)),
        "nonfinite": float(np.count_nonzero(~np.isfinite(q))),
        "root_z_min": float(np.min(q[:, 2])),
        "root_z_median": float(np.median(q[:, 2])),
        "root_z_max": float(np.max(q[:, 2])),
    }

    comparison: dict[str, Any] | None = None
    if args.compare_offline:
        from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

        offline_cfg = build_offline_weights_config(cfg)
        q_off, steps_off, stats_off, _ = _run_stream(
            offline_cfg,
            motion,
            frames,
            omit_root_pos=args.omit_root_pos,
            calibration=cal,
        )
        ee_off = summarize_ee_errors(steps_off, offline_cfg)
        checker = LocomotionRetargeter(
            args.robot,
            human_model=motion.human_model,
            self_collision=bool(args.self_collision),
            floor=not bool(args.no_floor),
        )
        safety = checker.sanity(q)
        safety_off = checker.sanity(q_off)
        comparison = {
            "offline_weights": {
                "ee_error": ee_off,
                "safety": safety_off,
                "latency": dataclasses.asdict(stats_off),
            },
            "teleop": {
                "ee_error": ee_summary,
                "safety": safety,
                "latency": dataclasses.asdict(stats),
            },
        }
        print(_format_comparison_table(ee_summary, ee_off, safety, safety_off, stats), flush=True)

    out_dir = args.out_dir if args.out_dir is not None else Path("teleop_locomotion") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    solve_s = float(sum(s.latency_ms for s in steps) / 1000.0)
    timing = {
        "compile_s": float(stats.compile_s),
        "solve_s": solve_s,
        "mean_latency_ms": float(stats.mean_ms),
        "p50_latency_ms": float(stats.p50_ms),
        "p95_latency_ms": float(stats.p95_ms),
        "hz": float(stats.hz),
    }
    human_meta = dict(motion.meta) if motion.meta else {"dataset": "custom", "clip": clip_name}
    result_meta: dict[str, Any] = {
        "mode": args.mode,
        "omit_root_pos": bool(args.omit_root_pos),
        "human_model": motion.human_model,
        "human_meta": human_meta,
        "config": cfg.base_config.path,
        "robot_config": cfg.robot_config.path,
        "self_collision": bool(cfg.self_collision),
        "floor_constraint": bool(cfg.floor_constraint),
        "clip_params": {
            "leg_scale": float(cal.leg_scale),
            "upper_scale": float(cal.upper_scale),
            "floor_dz": float(cal.floor_dz),
            "human_floor_z": float(cal.human_floor_z),
        },
    }
    loco_res = LocomotionResult(
        robot=cfg.robot,
        fps=float(motion.fps),
        q=q,
        joint_names=list(cfg.robot_config.joint_names),
        root_link=cfg.robot_config.root_link,
        timing=timing,
        meta=result_meta,
    )
    npz_path = loco_res.save(out_dir / f"{clip_name}.npz")

    latency_dict = dataclasses.asdict(stats)
    summary: dict[str, Any] = {
        "robot": cfg.robot,
        "mode": args.mode,
        "omit_root_pos": bool(args.omit_root_pos),
        "clip": clip_name,
        "frames": int(loco_res.num_frames),
        "fps": float(loco_res.fps),
        "out_npz": npz_path.name,
        "calibration": result_meta["clip_params"],
        "latency": latency_dict,
        "latency_ms": {
            "mean_ms": float(stats.mean_ms),
            "p50_ms": float(stats.p50_ms),
            "p95_ms": float(stats.p95_ms),
            "p99_ms": float(stats.p99_ms),
            "max_ms": float(stats.max_ms),
        },
        "ee_error": ee_summary,
        "safety": safety,
    }
    if comparison is not None:
        summary["comparison"] = comparison

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"{clip_name} ({cfg.robot}, {args.mode}): {loco_res.num_frames} frames, "
        f"p50={stats.p50_ms:.2f} ms ({stats.hz:.1f} Hz), "
        f"hand_pos={ee_summary['hand_pos_mean_mm']:.1f} mm, "
        f"hand_rot={ee_summary['hand_rot_mean_deg']:.2f} deg -> {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
