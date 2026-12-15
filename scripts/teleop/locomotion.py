"""Streaming humanoid locomotion teleoperation CLI and replay benchmark.

Streams human body motion frame-by-frame through
:class:`emr.tasks.teleop.LocomotionTeleopRetargeter` in either ``full``
(whole-body joint poses) or ``five_point`` (hands, feet, chest, pelvis rotation, with optional
``--omit-root-pos`` pelvis position inference) mode.

Writes ``<out-dir>/<clip>.npz`` (:class:`~emr.tasks.locomotion.LocomotionResult`,
compatible with ``scripts/visualize/locomotion.py`` and ``scripts/eval/locomotion.py``) and
``<out-dir>/summary.json`` containing :class:`~emr.tasks.teleop.LatencyStats`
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

from emr import paths

SHIPPED_LOCOMOTION_ROBOTS: tuple[str, ...] = (
    "unitree_g1",
    "unitree_h2",
    "tienkung",
    "agibot_x2",
    "agibot_a3",
    "booster_k1",
    "booster_t1",
    "roboparty_rp1",
    "limx_oli",
    "fourier_n1",
    "engineai_pm01",
    "engineai_t800",
    "unitree_r1",
    "unitree_r1_air",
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
    ap.add_argument(
        "--mode",
        choices=("full", "five_point", "four_point", "anchor5"),
        default="full",
        help="streaming tracker input mode",
    )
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


def generate_synthetic_locomotion_motion(num_frames: int = 60, fps: float = 60.0):
    """A short synthetic SMPL-X-like walk (no body model or dataset needed)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from emr.human.body import HumanMotion
    from emr.tasks.locomotion.offsets import SMPLX_TO_WORLD

    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    joint_names = tuple(x[0] for x in _SYNTHETIC_SMPLX_JOINTS)
    parents = np.array([x[1] for x in _SYNTHETIC_SMPLX_JOINTS], dtype=np.int64)
    rest = np.array([x[2] for x in _SYNTHETIC_SMPLX_JOINTS], dtype=np.float64)
    idx = {name: i for i, name in enumerate(joint_names)}
    n_joints = len(joint_names)
    local_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (num_frames, n_joints, 3, 3)).copy()
    phase = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    envelope = np.sin(np.pi * phase) ** 2
    wave = np.sin(2.0 * np.pi * phase) * envelope
    for t in range(num_frames):
        env = float(envelope[t])
        wv = float(wave[t])
        s_ang = 0.42 * env
        yaw = 0.24 * wv
        pitch = 0.14 * env
        for nm, eu in (
            ("pelvis", [0.35 * yaw, 0.15 * pitch]),
            ("spine1", [0.35 * yaw, 0.45 * pitch]),
            ("spine3", [0.30 * yaw, 0.40 * pitch]),
        ):
            local_rot[t, idx[nm]] = Rotation.from_euler("yx", eu).as_matrix()
        hip_r = Rotation.from_euler("x", -s_ang - 0.15 * pitch).as_matrix()
        knee_r = Rotation.from_euler("x", 2.0 * s_ang).as_matrix()
        ank_r = Rotation.from_euler("x", -s_ang + 0.15 * pitch).as_matrix()
        for side in ("left", "right"):
            local_rot[t, idx[f"{side}_hip"]], local_rot[t, idx[f"{side}_knee"]], local_rot[t, idx[f"{side}_ankle"]] = (
                hip_r,
                knee_r,
                ank_r,
            )
        local_rot[t, idx["left_shoulder"]], local_rot[t, idx["left_elbow"]], local_rot[t, idx["left_wrist"]] = (
            Rotation.from_euler("zyx", [-1.05 + 0.55 * env, 0.45 * env + 0.20 * wv, -0.25 * env]).as_matrix(),
            Rotation.from_euler("y", -0.35 - 0.75 * env).as_matrix(),
            Rotation.from_euler("xyz", [0.35 * wv, -0.25 * env, 0.20 * wv]).as_matrix(),
        )
        local_rot[t, idx["right_shoulder"]], local_rot[t, idx["right_elbow"]], local_rot[t, idx["right_wrist"]] = (
            Rotation.from_euler("zyx", [1.05 - 0.50 * env, -0.40 * env + 0.20 * wv, -0.25 * env]).as_matrix(),
            Rotation.from_euler("y", 0.35 + 0.70 * env).as_matrix(),
            Rotation.from_euler("xyz", [-0.30 * wv, 0.25 * env, -0.20 * wv]).as_matrix(),
        )
    rot_can = np.empty_like(local_rot)
    pos_can = np.empty((num_frames, n_joints, 3), dtype=np.float64)
    for j in range(n_joints):
        p = int(parents[j])
        rot_can[:, j] = local_rot[:, j] if p < 0 else rot_can[:, p] @ local_rot[:, j]
        pos_can[:, j] = rest[j] if p < 0 else pos_can[:, p] + np.einsum("tij,j->ti", rot_can[:, p], rest[j] - rest[p])
    pos_can += (
        0.5 * (rest[idx["left_ankle"]] + rest[idx["right_ankle"]])[None, :]
        - 0.5 * (pos_can[:, idx["left_ankle"]] + pos_can[:, idx["right_ankle"]])
    )[:, None, :]
    pos_can[:, :, 1] += (
        rest[idx["left_ankle"], 1] - np.minimum(pos_can[:, idx["left_ankle"], 1], pos_can[:, idx["right_ankle"], 1])
    )[:, None]
    meta: dict[str, Any] = {
        "format": "synthetic_teleop",
        "dataset": "synthetic",
        "clip": "standing_squat_reach_twist",
        "num_frames": int(num_frames),
        "fps": float(fps),
        "frames": [0, int(num_frames), 1],
        **({"single_frame": True} if num_frames == 1 else {}),
    }
    return HumanMotion(
        human_model="smplx",
        fps=float(fps),
        joint_names=joint_names,
        parents=parents,
        positions=np.einsum("ij,tkj->tki", SMPLX_TO_WORLD, pos_can),
        rotations=np.einsum("ij,tkjl->tkil", SMPLX_TO_WORLD, rot_can),
        rest_positions=rest,
        rest_up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        rest_ground=0.0,
        floor_z=0.0,
        meta=meta,
    )


def _resolve_motion_file(spec: str) -> Path:
    stems = [spec] + ([] if spec.endswith(".npz") else [f"{spec}.npz"])
    candidates = (c for s in stems for c in (Path(s), paths.resolve_repo_path(s), paths.resolve_data_path(s)))
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise SystemExit(f"motion file not found: {spec}")
    return found


def _load_human_motion_archive(path: Path):
    import numpy as np

    from emr.human.body import HumanMotion

    with np.load(path, allow_pickle=False) as a:
        if not {"human_model", "fps", "joint_names", "parents", "positions", "rotations", "rest_positions"}.issubset(
            a.files
        ):
            return None
        return HumanMotion(
            human_model=str(a["human_model"]),
            fps=float(a["fps"]),
            joint_names=tuple(str(n) for n in a["joint_names"]),
            parents=np.asarray(a["parents"], dtype=np.int64),
            positions=np.asarray(a["positions"], dtype=np.float64),
            rotations=np.asarray(a["rotations"], dtype=np.float64),
            rest_positions=np.asarray(a["rest_positions"], dtype=np.float64),
            rest_up=np.asarray(a["rest_up"], dtype=np.float64) if "rest_up" in a.files else np.array([0.0, 1.0, 0.0]),
            rest_ground=float(a["rest_ground"]) if "rest_ground" in a.files else 0.0,
            floor_z=float(a["floor_z"]) if "floor_z" in a.files else 0.0,
            meta=json.loads(str(a["meta_json"])) if "meta_json" in a.files else {"source": path.name},
        )


def load_input_motion(args: argparse.Namespace):
    """The motion of the CLI arguments (synthetic, GRAB, LAFAN1 or a motion file) and its clip name."""
    if args.synthetic:
        return generate_synthetic_locomotion_motion(
            num_frames=args.max_frames if args.max_frames is not None else 60,
            fps=args.fps if args.fps is not None else 60.0,
        ), "synthetic"
    if args.grab is not None:
        from emr.datasets.grab import load_grab_body

        motion = load_grab_body(
            args.grab, args.grab_root, target_fps=args.fps if args.fps is not None else 30.0, model_dir=args.body_models
        )
        clip_name = "grab_" + args.grab.replace("/", "_").removesuffix(".npz")
    elif args.lafan1 is not None:
        from emr.human.soma import load_motion_npz

        stem = args.lafan1.removesuffix(".npz")
        candidates = (f"lafan1_soma/{stem}.npz", f"lafan1_smplx/{stem}.npz", args.lafan1)
        resolved = next(
            (paths.resolve_data_path(rc) for rc in candidates if paths.resolve_data_path(rc).is_file()), None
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
            from emr.human.soma import load_motion_npz

            motion = load_motion_npz(resolved, model_dir=args.body_models)
        clip_name = resolved.stem
    if args.max_frames is not None:
        motion = motion.slice(0, args.max_frames)
    if args.fps is not None and abs(float(motion.fps) - float(args.fps)) > 1e-9:
        motion = dataclasses.replace(motion, fps=float(args.fps))
    return motion, clip_name


def build_stream_frames(motion, *, mode: str, omit_root_pos: bool):
    """Per-frame teleop inputs of a motion for ``mode`` (full body, five, four, or Anchor 1 5-pose trackers)."""
    from emr.tasks.teleop.types import Anchor5Frame, FivePointFrame, FourPointFrame, FullBodyFrame

    if mode == "full":
        return [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "anchor5":
        return [Anchor5Frame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "four_point":
        # Pure 4-point teleop has no pelvis/chest tracker: hands and feet only.
        return [
            FourPointFrame.from_motion(motion, t, include_root_rot=False, include_root_pos=False)
            for t in range(motion.num_frames)
        ]
    return [FivePointFrame.from_motion(motion, t, include_root_pos=not omit_root_pos) for t in range(motion.num_frames)]


def build_teleop_config(args: argparse.Namespace, human_model: str):
    """The teleop config of the CLI arguments."""
    from emr.tasks.teleop import LocomotionTeleopConfig

    overrides: dict[str, Any] = {
        "self_collision": bool(args.self_collision),
        "floor_constraint": not bool(args.no_floor),
        **{
            a: float(getattr(args, a))
            for a in ("ee_pos_weight", "ee_rot_weight", "gain", "fps")
            if getattr(args, a) is not None
        },
    }
    if args.substeps is not None:
        overrides["substeps"] = int(args.substeps)
    return LocomotionTeleopConfig.from_robot(args.robot, mode=args.mode, human_model=human_model, **overrides)


def build_offline_weights_config(teleop_cfg):
    """The offline locomotion config with the frames and weights of a teleop config (for
    the ``--offline`` comparison)."""
    from emr.tasks.teleop import TeleopFrameSpec, classify_frame_role

    base = teleop_cfg.base_config
    frames = []
    has_hand = {"left_hand": False, "right_hand": False}
    by_link_rot = {f.robot: f.rot_offset_wxyz for f in teleop_cfg.base_config.frames}
    for f in base.frames:
        role = classify_frame_role(f)
        if role in has_hand:
            has_hand[role] = True
        if not (
            (teleop_cfg.mode == "five_point" and role == "limb")
            or (teleop_cfg.mode in ("four_point", "anchor5") and role in ("limb", "chest"))
        ):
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
                    rot_offset_wxyz=by_link_rot.get(link, (1.0, 0.0, 0.0, 0.0)),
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


def summarize_ee_errors(steps: Sequence[Any], cfg) -> dict[str, Any]:
    """Mean and max end-effector position (mm) and rotation (deg) errors of the steps, per
    link and per hand / foot group. Untracked groups report ``None``."""
    import numpy as np

    link_to_role = {f.robot: f.role for f in cfg.frames}
    pos_tracked_roles = {f.role for f in cfg.frames if float(f.pos_weight) > 0.0}
    rot_tracked_roles = {f.role for f in cfg.frames if float(f.rot_weight) > 0.0}
    hand_roles = {"left_hand", "right_hand"}
    foot_roles = {"left_foot", "right_foot"}
    pos_by_key = {}
    rot_by_key = {}
    hand_pos = []
    foot_pos = []
    all_pos = []
    hand_rot = []
    foot_rot = []
    all_rot = []
    for step in steps:
        for src, scale, tracked, by_key, h_l, f_l, a_l in (
            (step.ee_pos_error_m, 1000.0, pos_tracked_roles, pos_by_key, hand_pos, foot_pos, all_pos),
            (step.ee_rot_error_deg, 1.0, rot_tracked_roles, rot_by_key, hand_rot, foot_rot, all_rot),
        ):
            for key, val in src.items():
                role = key if key in (hand_roles | foot_roles) else link_to_role.get(key)
                if role is not None and role not in tracked:
                    continue
                v = float(val) * scale
                by_key.setdefault(key, []).append(v)
                if role in hand_roles:
                    h_l.append(v)
                    a_l.append(v)
                elif role in foot_roles:
                    f_l.append(v)
                    a_l.append(v)

    def _agg(vals: Sequence[float]) -> tuple[float | None, float | None]:
        if not vals:
            return None, None
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), float(np.max(a))

    hp_m, hp_x = _agg(hand_pos)
    fp_m, fp_x = _agg(foot_pos)
    ep_m, ep_x = _agg(all_pos or [v for vs in pos_by_key.values() for v in vs])
    hr_m, hr_x = _agg(hand_rot)
    fr_m, fr_x = _agg(foot_rot)
    er_m, er_x = _agg(all_rot or [v for vs in rot_by_key.values() for v in vs])
    per_target = {
        k: {
            **(
                {}
                if k not in pos_by_key
                else dict(zip(("pos_mean_mm", "pos_max_mm"), _agg(pos_by_key[k]), strict=True))
            ),
            **(
                {}
                if k not in rot_by_key
                else dict(zip(("rot_mean_deg", "rot_max_deg"), _agg(rot_by_key[k]), strict=True))
            ),
        }
        for k in sorted(set(pos_by_key) | set(rot_by_key))
    }
    return {
        "hand_pos_mean_mm": hp_m,
        "hand_pos_max_mm": hp_x,
        "foot_pos_mean_mm": fp_m,
        "foot_pos_max_mm": fp_x,
        "ee_pos_mean_mm": ep_m,
        "ee_pos_max_mm": ep_x,
        "hand_rot_mean_deg": hr_m,
        "hand_rot_max_deg": hr_x,
        "foot_rot_mean_deg": fr_m,
        "foot_rot_max_deg": fr_x,
        "ee_rot_mean_deg": er_m,
        "ee_rot_max_deg": er_x,
        "converged_rate": float(np.mean([bool(s.converged) for s in steps])) if steps else 1.0,
        "per_target": per_target,
    }


def _run_stream(cfg, motion, frames: Sequence[Any], *, omit_root_pos: bool, calibration=None):
    import numpy as np

    from emr.tasks.teleop import LatencyStats, LocomotionTeleopRetargeter

    rt = LocomotionTeleopRetargeter(cfg.robot, config=cfg, calibration=calibration)
    cal = (
        calibration
        if calibration is not None
        else (
            rt.calibrate_from_frame(frames[0], floor_z=float(motion.floor_z))
            if omit_root_pos or cfg.mode in ("four_point", "anchor5")
            else rt.calibrate_from_motion(motion)
        )
    )
    compile_s = float(rt.warmup())
    rt.reset()
    steps = [rt.step(frame, dt=1.0 / float(motion.fps)) for frame in frames]
    stats = rt.latency_stats()
    if stats.count != len(steps) or (stats.compile_s == 0.0 and compile_s > 0.0):
        stats = LatencyStats.from_samples_ms(
            [s.latency_ms for s in steps], compile_s=compile_s if stats.compile_s == 0.0 else stats.compile_s
        )
    return np.stack([s.q for s in steps], axis=0), steps, stats, cal


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy as np

    from emr.solvers import configure_jax_env
    from emr.tasks.locomotion.result import LocomotionResult

    configure_jax_env()
    paths.use_relative_warning_paths()
    motion, clip_name = load_input_motion(args)
    frames = build_stream_frames(motion, mode=args.mode, omit_root_pos=args.omit_root_pos)
    cfg = build_teleop_config(args, motion.human_model).replace(fps=float(motion.fps))
    q, steps, stats, cal = _run_stream(cfg, motion, frames, omit_root_pos=args.omit_root_pos)
    ee_summary = summarize_ee_errors(steps, cfg)
    safety: dict[str, float] = {
        "frames": float(len(q)),
        "nonfinite": float(np.count_nonzero(~np.isfinite(q))),
        "root_z_min": float(np.min(q[:, 2])),
        "root_z_median": float(np.median(q[:, 2])),
        "root_z_max": float(np.max(q[:, 2])),
    }
    comparison = None
    if args.compare_offline:
        from emr.tasks.locomotion.engine import LocomotionRetargeter

        offline_cfg = build_offline_weights_config(cfg)
        q_off, steps_off, stats_off, _ = _run_stream(
            offline_cfg, motion, frames, omit_root_pos=args.omit_root_pos, calibration=cal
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
            "offline_weights": {"ee_error": ee_off, "safety": safety_off, "latency": dataclasses.asdict(stats_off)},
            "teleop": {"ee_error": ee_summary, "safety": safety, "latency": dataclasses.asdict(stats)},
        }
        off_hp = "n/a" if ee_off["hand_pos_mean_mm"] is None else f"{ee_off['hand_pos_mean_mm']:.2f}"
        tel_hp = "n/a" if ee_summary["hand_pos_mean_mm"] is None else f"{ee_summary['hand_pos_mean_mm']:.2f}"
        print(f"hand_pos_mm: offline {off_hp} vs teleop {tel_hp}", flush=True)
    out_dir = args.out_dir if args.out_dir is not None else Path("teleop_locomotion") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result_meta: dict[str, Any] = {
        "mode": args.mode,
        "omit_root_pos": bool(args.omit_root_pos),
        "human_model": motion.human_model,
        "human_meta": dict(motion.meta) if motion.meta else {"dataset": "custom", "clip": clip_name},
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
        timing={
            "compile_s": float(stats.compile_s),
            "solve_s": float(sum(s.latency_ms for s in steps) / 1000.0),
            "mean_latency_ms": float(stats.mean_ms),
            "p50_latency_ms": float(stats.p50_ms),
            "p95_latency_ms": float(stats.p95_ms),
            "hz": float(stats.hz),
        },
        meta=result_meta,
    )
    npz_path = loco_res.save(out_dir / f"{clip_name}.npz")
    summary: dict[str, Any] = {
        "robot": cfg.robot,
        "mode": args.mode,
        "omit_root_pos": bool(args.omit_root_pos),
        "clip": clip_name,
        "frames": int(loco_res.num_frames),
        "fps": float(loco_res.fps),
        "out_npz": npz_path.name,
        "calibration": result_meta["clip_params"],
        "latency": dataclasses.asdict(stats),
        "latency_ms": {k: float(getattr(stats, k)) for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")},
        "ee_error": ee_summary,
        "safety": safety,
        **({"comparison": comparison} if comparison is not None else {}),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    hand_pos_str = (
        "n/a" if ee_summary["hand_pos_mean_mm"] is None else f"{ee_summary['hand_pos_mean_mm']:.1f} mm"
    )
    hand_rot_str = (
        "n/a" if ee_summary["hand_rot_mean_deg"] is None else f"{ee_summary['hand_rot_mean_deg']:.2f} deg"
    )
    print(
        f"{clip_name} ({cfg.robot}, {args.mode}): {loco_res.num_frames} frames, "
        f"p50={stats.p50_ms:.2f} ms ({stats.hz:.1f} Hz), hand_pos={hand_pos_str}, "
        f"hand_rot={hand_rot_str} -> {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
