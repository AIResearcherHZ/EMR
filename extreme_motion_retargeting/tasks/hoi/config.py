"""Configuration and robot-mapping helpers for the HOI methods.

:class:`HOIConfig` holds the settings of ``hand_first`` (``HOIConfig.fast``: ``hand_first_fast``), :data:`DEFAULTS` its
plain dict view (the keys ``--set`` overrides); :class:`TwoStageConfig` / :data:`TWO_STAGE_DEFAULTS` those of
``two_stage`` (``ArchBConfig``, ``ARCH_B_DEFAULTS`` and ``ARCH_B_TO_HAND_FIRST`` stay as aliases). The helpers adapt a
body's locomotion configuration for whole-body HOI (:func:`robot_settings`, :func:`load_body_config`,
:func:`torso_link`, :func:`foot_links`, :func:`arm_links`)."""

from __future__ import annotations

import dataclasses
from typing import Any

HUMAN_MODEL = "smplx"
TORSO_HUMAN_JOINT = "spine3"
FOOT_EFFECTORS = ("left_foot", "right_foot")
FINGER_MODES = ("frozen", "track", "joint")
# finger_mode values the 0.2 body solver does not run: in 0.1.9 they solved the finger joints inside the whole-body
# QP of the former 80-DoF body stage (paper HOI ablation rows); the v0.1.9.2 tag still has them
FINGER_MODES_0_1 = ("track", "joint")
# hand_first settings removed in 0.2.0 (they were read by the former body stage only)
REMOVED_SETTINGS = {
    "smooth_elbow_extra_iters": "the 0.2 body solver has no extra elbow-row iterations",
    "smooth_elbow_start_iter": "the 0.2 body solver has no elbow-row start iteration",
    "smooth_elbow_bind_scale": "the 0.2 body solver has no elbow-row bind scale",
}


def check_finger_mode(mode: str) -> None:
    """Raise ``ValueError`` unless ``mode`` is a finger mode this release runs ("frozen")."""
    if mode not in FINGER_MODES:
        raise ValueError(f"hand_first: unknown finger_mode {mode!r}, expected one of {FINGER_MODES}")
    if mode in FINGER_MODES_0_1:
        raise ValueError(
            f"hand_first: finger_mode {mode!r} (free fingers in the whole-body solve, the paper's HOI ablation rows) "
            "is not available in EMR 0.2: the body solver keeps the hand stage's fingers ('frozen'). Use the v0.1.9.2 "
            "git tag (the 0.1.x release line) to run it"
        )


def _resolve_robot_cfg(cfg: Any, robot: str | None, method: str) -> Any:
    if robot is not None:
        for key, value in robot_settings(robot).items():
            if (cur := getattr(cfg, key)) is None:
                setattr(cfg, key, value)
            elif key == "hand" and cur != value:
                raise ValueError(f"{method}: hand {cur!r} is not {robot}'s hand {value!r}")
    return cfg


class _ConfigBase:
    _method = ""

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, overrides: dict[str, Any] | None = None, *, robot: str | None = None) -> Any:
        raw = dict(overrides or {})
        if removed := sorted(set(raw) & set(getattr(cls, "_removed", {}))):
            raise KeyError(
                f"{cls._method}: settings removed in 0.2.0: " + "; ".join(f"{k} ({cls._removed[k]})" for k in removed)
            )
        if unknown := (set(raw) - {f.name for f in dataclasses.fields(cls)}):
            raise KeyError(f"{cls._method}: unknown settings {sorted(unknown)}")
        return _resolve_robot_cfg(cls(**raw), robot, cls._method)


def _cfg_cls(name: str, method: str, spec: dict[str, Any], extra_ns: dict[str, Any] | None = None) -> Any:
    fields = [(k, Any if v is None else type(v), v) for k, v in spec.items()]
    return dataclasses.make_dataclass(
        name, fields, bases=(_ConfigBase,), namespace={"__module__": __name__, "_method": method, **(extra_ns or {})}
    )


_SHARED_HEAD = {
    "hand": None,
    "preset": "keypoints",
    "object_parts": None,
    "object_parts_arctic": None,
    "object_parts_humoto": None,
    "object_max_planes": 32,
    "delta_max_mm_with_parts": 4.5,
    "near_m": 0.05,
    "far_m": 0.25,
    "near_rot_sigma_frames": 6.0,
    "near_pos_sigma_frames": 3.0,
    "free_sigma_frames": 6.0,
    "contact_ramp": 10,
}

_HF_SPEC = {
    **_SHARED_HEAD,
    "body_config": None,
    "sigma_rot": None,
    "sigma_pos": None,
    "steps_per_frame": 3,
    "palm_pos_weight": 300.0,
    "palm_rot_weight": 100.0,
    "palm_free_scale": 0.1,
    "palm_gain": None,
    "plant_weight": 1000.0,
    "no_slip_weight": 5000.0,
    "pelvis_pos_weight": 300.0,
    "torso_rot_weight": 200.0,
    "elbow_pos_weight": 0.0,
    "sc_hand_hand_margin_m": -0.003,
    "floor_sphere_rows": 16,
    "qp_ruiz": True,
    "smooth": True,
    "smooth_iters": 4,
    "smooth_w_acc": 1.4,
    "smooth_w_pelvis_acc": 8.0,
    "smooth_w_rot_acc": 1.0,
    "smooth_w_palm_mm": 3.0,
    "smooth_w_palm_deg": 3.0,
    "smooth_w_foot_mm": 5.0,
    "smooth_w_swing_mm": 0.3,
    "smooth_w_prior": 5.0,
    "smooth_prior_waist": 40.0,
    "smooth_prior_base_rot": 40.0,
    "smooth_w_pelvis_mm": 1.0,
    "smooth_w_vel": 0.0,
    "smooth_w_trunk_deg": 10.0,
    "arm_dir_held_scale": 3.0,
    "arm_dir_held_sigma_frames": 8.0,
    "smooth_w_arm_dir_cm": 2.0,
    "smooth_w_floor_mm": 30.0,
    "smooth_w_self_mm": 1.0,
    "smooth_active_rounds": 3,
    "smooth_damping": 30.0,
    "smooth_pelvis_point": "hip_centre",
    "smooth_w_knee_deg": 2.0,
    "knee_sigma_frames": 2.0,
    "smooth_w_elbow_cm": 5.0,
    "smooth_elbow_free_scale": 0.3,
    "smooth_elbow_hold_iters": 1,
    "track_w_joint": 300.0,
    "track_w_pelvis": 1000.0,
    "track_palm_scale": 1.0,
    "track_steps": 2,
    "finger_mode": "frozen",
    "head_relation": True,
    "head_near_m": 0.20,
    "head_far_m": 0.30,
    "head_sigma_frames": 2.0,
    "head_clearance_m": 0.003,
    "head_max_offset_m": 0.08,
    "head_robot_hull_points": 200,
    "head_slabs": 6,
    "rest_speed_mps": 0.01,
    "feedback": "shift",
    # jitter fixes, defaults since 0.1.9.2 (2026-12-08); the off values give the former output:
    # stance target lock of the feet (0: off, the no-slip hold only): the stance foot comes to rest and leaves with
    # continuous velocity (H2 swing-foot snaps)
    "stance_lock_frames": 8,
    "stance_lock_settle": 5,
    "stance_ramp_frames": 4,
    # joint-limit rows in the trajectory smoothing (per degree past a limit; 0: off, the joints are only clipped
    # after the smoothing, a kink where a joint stops dead at a limit and leaves it at full speed)
    "smooth_w_limit_deg": 30.0,
    # rest-hold ramp of the object: "smooth" (half-cosine, flicker-split rests merged) or "linear" (former, 4 frames)
    "rest_ramp_frames": 8,
    "rest_ramp": "smooth",
    # running median (frames) of the gated projection's correction (None: BODY_DEFAULTS, 3; 0: off)
    "projection_median": None,
}

_TS_SPEC = {
    **_SHARED_HEAD,
    "wrist_rows": None,
    "topology_stride": None,
    "hold_keyframe_stride": None,
    "refit": True,
    "refit_mm": 3.0,
    "refit_deg": 2.0,
    "refit_sigma_frames": 2.0,
    "body_config": None,
    "sweep_steps": 2,
    "palm_pos_weight": 300.0,
    "palm_rot_weight": 100.0,
    "palm_free_scale": 0.1,
    "plant_weight": 1000.0,
    "no_slip_weight": 5000.0,
    "pelvis_pos_weight": 300.0,
    "torso_rot_weight": 200.0,
    "forearm_weight": None,
    "sc_hand_hand_margin_m": -0.003,
    "floor_sphere_rows": 16,
    "refine_iters": 3,
    "refine_w_acc": 1.4,
    "refine_w_pelvis_acc": 8.0,
    "refine_w_rot_acc": 1.0,
    "refine_w_palm_mm": 3.0,
    "refine_w_palm_deg": 3.0,
    "refine_w_foot_mm": 5.0,
    "refine_w_prior": 5.0,
    "refine_w_trunk_deg": 10.0,
    "refine_w_arm_dir_cm": 2.0,
    "refine_w_elbow_cm": 5.0,
    "refine_w_knee_deg": 2.0,
    "refine_w_floor_mm": 30.0,
    "refine_w_self_mm": 1.0,
    "refine_damping": 30.0,
    "projection": True,
    "object_rows": True,
    "object_spheres": 24,
    "head_relation": True,
    "head_near_m": 0.20,
    "head_far_m": 0.30,
    "head_max_offset_m": 0.08,
    "head_clearance_m": 0.003,
    "rest_speed_mps": 0.01,
    # running median (frames) of the gated projection's correction (None: BODY_DEFAULTS, 3; 0: off)
    "projection_median": None,
}


@classmethod
def _hoi_fast(cls: Any, overrides: dict[str, Any] | None = None, *, robot: str | None = None) -> Any:
    return cls.from_dict(
        {
            "preset": "keypoints_fast",
            "steps_per_frame": 2,
            "sc_hand_hand_margin_m": 0.0,
            "qp_ruiz": False,
            "smooth_iters": 2,
            "smooth_active_rounds": 2,
            "smooth_w_knee_deg": 2.5,
            "smooth_elbow_hold_iters": 1,
            "track_steps": 1,
            "head_robot_hull_points": 64,
            # the jitter fixes made default for hand_first in 0.1.9.2 were not measured on hand_first_fast: it keeps
            # the former settings
            "stance_lock_frames": 0,
            "rest_ramp": "linear",
            "rest_ramp_frames": 4,
            "smooth_w_limit_deg": 0.0,
            "projection_median": 0,
            **(overrides or {}),
        },
        robot=robot,
    )


HOIConfig = _cfg_cls("HOIConfig", "hand_first", _HF_SPEC, {"fast": _hoi_fast, "_removed": REMOVED_SETTINGS})
DEFAULTS: dict[str, Any] = HOIConfig().to_dict()
TwoStageConfig = _cfg_cls("TwoStageConfig", "two_stage", _TS_SPEC)
TWO_STAGE_DEFAULTS: dict[str, Any] = TwoStageConfig().to_dict()
TWO_STAGE_TO_HAND_FIRST: dict[str, str] = {
    "sweep_steps": "steps_per_frame",
    "refine_iters": "smooth_iters",
    "refine_w_acc": "smooth_w_acc",
    "refine_w_pelvis_acc": "smooth_w_pelvis_acc",
    "refine_w_rot_acc": "smooth_w_rot_acc",
    "refine_w_palm_mm": "smooth_w_palm_mm",
    "refine_w_palm_deg": "smooth_w_palm_deg",
    "refine_w_foot_mm": "smooth_w_foot_mm",
    "refine_w_prior": "smooth_w_prior",
    "refine_w_trunk_deg": "smooth_w_trunk_deg",
    "refine_w_arm_dir_cm": "smooth_w_arm_dir_cm",
    "refine_w_elbow_cm": "smooth_w_elbow_cm",
    "refine_w_knee_deg": "smooth_w_knee_deg",
    "refine_w_floor_mm": "smooth_w_floor_mm",
    "refine_w_self_mm": "smooth_w_self_mm",
    "refine_damping": "smooth_damping",
}
ArchBConfig = TwoStageConfig
ARCH_B_DEFAULTS = TWO_STAGE_DEFAULTS
ARCH_B_TO_HAND_FIRST = TWO_STAGE_TO_HAND_FIRST


def robot_settings(robot: str) -> dict[str, str]:
    """The robot-configuration settings of a humanoid-with-hands ``robot``: ``hand`` (its hand) and ``body_config`` (the
    locomotion config ``smplx_to_<its body>``)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    hoi = HOIRobotConfig.load(robot)
    return {"hand": hoi.hand, "body_config": f"{HUMAN_MODEL}_to_{hoi.body}"}


_SC_BASE = {
    "max_rows": 64,
    "gain": 30.0,
    "selection": "links",
    "zero_pose_clearance": True,
    "penalty": 1e8,
    "pairs_per_link": 4,
    "multi_links": 4,
}
HOI_BODY_SELF_COLLISION: dict[str, dict[str, Any]] = {
    "unitree_g1": {
        **_SC_BASE,
        "margin": 0.002,
        "extra_pairs": (("torso_link", "left_shoulder_yaw_link"), ("torso_link", "right_shoulder_yaw_link")),
    },
    "unitree_h2": {**_SC_BASE, "margin": 0.006},
    "roboparty_rp1": {**_SC_BASE, "margin": 0.006},
}
HOI_UNLOCKED_JOINTS = ("head_pitch_joint", "head_yaw_joint")
# HOI's stance settings in place of the locomotion defaults: the no-slip stance task without the stance target lock
# (target_lock_frames 0, no_slip_weight 600, no ramp-in, a 2-frame blend, no push-off speed gate (speed_fade 0)); HOI's
# own no_slip_weight / plant_weight and stance_lock_* settings apply on top
HOI_BODY_CONTACT_LOCK = {
    "target_lock_frames": 0,
    "no_slip_weight": 600.0,
    "ramp_in_frames": 0,
    "blend_frames": 2,
    "speed_fade": 0.0,
}
HOI_BODY_SOLVER = {"root_smooth_weight": 0.0, "sca_smooth_weight": 0.0}


def load_body_config(body_config: str) -> Any:
    """The locomotion config named by ``body_config`` (``smplx_to_unitree_g1``), with HOI's floor and self-collision
    settings (``HOI_BODY_SELF_COLLISION``), without the locomotion limits of ``HOI_UNLOCKED_JOINTS`` and with HOI's
    stance / smoothing settings (``HOI_BODY_CONTACT_LOCK``, ``HOI_BODY_SOLVER``)."""
    from extreme_motion_retargeting.tasks.locomotion.config import SelfCollisionSpec, load_locomotion_config

    human, _, body_robot = str(body_config).partition("_to_")
    lcfg = load_locomotion_config(human, body_robot) if body_robot else load_locomotion_config(body_config)
    if lcfg.robot not in HOI_BODY_SELF_COLLISION:
        raise ValueError(f"{lcfg.name}: no HOI body self-collision settings for {lcfg.robot!r}")
    limits = {k: v for k, v in lcfg.joint_limit_overrides.items() if k not in HOI_UNLOCKED_JOINTS}
    return dataclasses.replace(
        lcfg,
        floor=dataclasses.replace(lcfg.floor, body_points=None),
        joint_limit_overrides=limits,
        self_collision=SelfCollisionSpec(**HOI_BODY_SELF_COLLISION[lcfg.robot]),
        contact_lock=dataclasses.replace(lcfg.contact_lock, **HOI_BODY_CONTACT_LOCK),
        solver=dataclasses.replace(lcfg.solver, **HOI_BODY_SOLVER),
    )


def torso_link(lcfg: Any) -> str:
    """The robot torso: the link of the locomotion frame that tracks the human ``spine3`` (G1 / H2: ``torso_link``)."""
    links = [f.robot for f in lcfg.frames if f.human == TORSO_HUMAN_JOINT]
    if len(links) != 1:
        raise ValueError(f"{lcfg.name}: {len(links)} frames track {TORSO_HUMAN_JOINT}, the torso needs one")
    return links[0]


def foot_links(model_config: Any) -> tuple[str, str]:
    """(left, right) foot links: the foot end effectors' links (G1: ankle_roll_link, H2: ankle_pitch_link), as the
    evaluator's foot samples."""
    ee = model_config.end_effectors
    return tuple(model_config.joint_to_child[ee[k].parent_joint] for k in FOOT_EFFECTORS)


def arm_links() -> tuple[str, str, str]:
    """Shoulder, elbow and wrist points of an arm (link suffixes): the evaluator's arm segments
    (``eval.hoi.ROBOT_SEGMENTS``: upper arm shoulder_roll -> elbow, forearm elbow -> wrist_roll)."""
    from extreme_motion_retargeting.eval.hoi import ROBOT_SEGMENTS

    ua, fa = ROBOT_SEGMENTS["upper_arm"], ROBOT_SEGMENTS["forearm"]
    assert ua[1] == fa[0]
    return ua[0], ua[1], fa[1]


__all__ = [
    "ARCH_B_DEFAULTS",
    "ARCH_B_TO_HAND_FIRST",
    "DEFAULTS",
    "FINGER_MODES",
    "FINGER_MODES_0_1",
    "FOOT_EFFECTORS",
    "HOI_BODY_CONTACT_LOCK",
    "HOI_BODY_SELF_COLLISION",
    "HOI_BODY_SOLVER",
    "HOI_UNLOCKED_JOINTS",
    "HUMAN_MODEL",
    "REMOVED_SETTINGS",
    "TORSO_HUMAN_JOINT",
    "TWO_STAGE_DEFAULTS",
    "TWO_STAGE_TO_HAND_FIRST",
    "ArchBConfig",
    "HOIConfig",
    "TwoStageConfig",
    "arm_links",
    "check_finger_mode",
    "foot_links",
    "load_body_config",
    "robot_settings",
    "torso_link",
]
