"""Registry of EMR: robots, end effectors, human models, tasks and their configs.

GMR-style: one place that names every supported (or planned) model and points to its files.
Paths are relative to a named root and resolved by the helpers below, never stored absolute:

* robot model files (URDF / MJCF) are relative to ``paths.ASSETS_DIR`` (fetched by
  ``scripts/setup/fetch_assets.py``, see docs/ASSETS.md);
* robot configs, task configs and dataset manifests are relative to ``paths.CONFIG_DIR`` (the
  ``configs/`` directory of the package, tracked);
* human body models are relative to ``paths.DATA_DIR`` (licensed, downloaded by the user).

``status`` is ``"implemented"`` (usable today), ``"planned"`` (on the roadmap; files may be
fetched already but no code uses them) or ``"todo"`` (wanted, not scheduled).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from extreme_motion_retargeting.paths import ASSETS_DIR, CONFIG_DIR, DATA_DIR

STATUSES: tuple[str, ...] = ("implemented", "planned", "todo")


@dataclass(frozen=True)
class RobotEntry:
    """A robot or end effector.

    Attributes:
        kind: ``"humanoid"``, ``"hand"`` or ``"gripper"``.
        status: one of :data:`STATUSES`.
        model: robot description relative to the assets root (None when not fetched by EMR).
        config: EMR robot config relative to the config root (None until implemented).
        asset: name of the asset group in ``scripts/setup/fetch_assets.py`` / docs/ASSETS.md.
        description: one line.
    """

    kind: str
    status: str
    model: str | None = None
    config: str | None = None
    asset: str | None = None
    description: str = ""

    @property
    def model_path(self) -> Path | None:
        return None if self.model is None else ASSETS_DIR / self.model

    @property
    def config_path(self) -> Path | None:
        return None if self.config is None else CONFIG_DIR / self.config


@dataclass(frozen=True)
class HumanModelEntry:
    """A human motion representation.

    Attributes:
        status: one of :data:`STATUSES`.
        parts: what it covers (``"hand"``, ``"body+hands"``, ``"skeleton"``).
        model: model file or directory relative to the data root (None when the format needs none).
        description: one line.
    """

    status: str
    parts: str
    model: str | None = None
    description: str = ""

    @property
    def model_path(self) -> Path | None:
        return None if self.model is None else DATA_DIR / self.model


@dataclass(frozen=True)
class TaskEntry:
    """A retargeting task: its module and its per (human model, robot) configs."""

    status: str
    module: str
    configs: dict[tuple[str, str], str]
    description: str = ""

    def config_path(self, human: str, robot: str) -> Path:
        try:
            return CONFIG_DIR / self.configs[(human, robot)]
        except KeyError:
            raise KeyError(f"no {self.module.rsplit('.', 1)[-1]} config for {human} -> {robot}") from None


ROBOTS: dict[str, RobotEntry] = {
    # ---- end effectors
    "sharpa_wave": RobotEntry(
        "hand", "implemented", "robots/sharpa_wave/right_sharpa_wave.urdf", "robots/sharpa_wave.json",
        "sharpa_wave", "SHARPA Wave right hand, 22 DoF, tactile fingertip pads"),
    "unitree_dex5": RobotEntry(
        "hand", "implemented", "robots/unitree_dex5_emr/Dex5-URDF-R/dex5_right_emr.urdf", "robots/unitree_dex5.json",
        "unitree_ros", "Unitree Dex5-1 right hand, 20 DoF (vendor URDF plus fingertip frames, scripts/setup/derive_dex5.py)"),
    "wuji_hand2": RobotEntry(
        "hand", "implemented", "robots/wuji_hand2/urdf/right.urdf", "robots/wuji_hand2.json",
        "wuji_hand2", "Wuji Hand 2.2 right hand, 20 DoF, tactile fingertip sensor pads"),
    "rp_hand": RobotEntry(
        "hand", "implemented", "robots/rp_hand_emr/DH116S-R000-A1/rp_hand_right_emr.urdf", "robots/rp_hand.json",
        "rp_hand", "RoboParty RP Hand (DH116S) right hand, 6 actuated DoF + 5 quadratic coupled joints (vendor URDF "
        "plus fingertip / DIP frames and convex collision shells, scripts/setup/derive_rp_hand.py)"),
    # ---- humanoids
    "unitree_g1": RobotEntry(
        "humanoid", "implemented", "robots/unitree_g1/g1_29dof_rev_1_0.urdf", "robots/unitree_g1.json",
        "unitree_ros", "Unitree G1, 29 DoF"),
    "unitree_h2": RobotEntry(
        "humanoid", "implemented", "robots/unitree_h2/H2.urdf", "robots/unitree_h2.json", "unitree_ros",
        "Unitree H2, 31 DoF (12 leg, 3 waist, 2 head, 14 arm)"),
    "agibot_a3": RobotEntry(
        "humanoid", "implemented", "robots/agibot_a3/urdf/model.urdf", "robots/agibot_a3.json", "agibot_a3",
        "AgiBot Expedition A3 (P1.0, about 1.7 m), 31 DoF (12 leg, 3 waist, 2 head, 14 arm)"),
    "agibot_x2": RobotEntry(
        "humanoid", "implemented", "robots/agibot_x2/X2-Ultra.urdf", "robots/agibot_x2.json", "agibot_x2",
        "AgiBot Lingxi X2 Ultra (about 1.3 m), 31 DoF (12 leg, 3 waist, 2 head, 14 arm)"),
    "booster_k1": RobotEntry(
        "humanoid", "implemented", "robots/booster_k1/K1_22dof.urdf", "robots/booster_k1.json", "booster_k1",
        "Booster Robotics K1 (kid size, about 0.95 m), 22 DoF (12 leg, 2 head, 8 arm; no waist, no wrist)"),
    "tienkung": RobotEntry(
        "humanoid", "implemented", "robots/tienkung/urdf/tiangong3_emr.urdf", "robots/tienkung.json", "tienkung",
        "X-Humanoid Tien Kung 3.0 (tiangong3 V3, about 1.7 m), 31 DoF (12 leg, 3 waist, 2 head, 14 arm)"),
    "roboparty_rp1": RobotEntry(
        "humanoid", "implemented", "robots/roboparty_rp1/urdf/rp1.urdf", "robots/roboparty_rp1.json", "roboparty_rp1",
        "RoboParty RP1 (about 1.35 m), 28 DoF (12 leg, 2 waist, 14 arm)"),
    # ---- humanoids with dexterous hands (HOI; the model is derived: robots/hoi_robot.py)
    "unitree_g1_sharpa_wave": RobotEntry(
        "humanoid", "implemented", None, "robots/unitree_g1_sharpa_wave.json", "unitree_ros",
        "Unitree G1, 29 DoF, with a SHARPA Wave hand on each wrist (left = mirrored right), 73 DoF"),
    "unitree_g1_dex5": RobotEntry(
        "humanoid", "implemented", None, "robots/unitree_g1_dex5.json", "unitree_ros",
        "Unitree G1, 29 DoF, with a Unitree Dex5-1 hand on each wrist (left = mirrored right), 69 DoF"),
    "unitree_h2_sharpa_wave": RobotEntry(
        "humanoid", "implemented", None, "robots/unitree_h2_sharpa_wave.json", "unitree_ros",
        "Unitree H2, 31 DoF, with a SHARPA Wave hand on each wrist (left = mirrored right), 75 DoF"),
    "unitree_h2_dex5": RobotEntry(
        "humanoid", "implemented", None, "robots/unitree_h2_dex5.json", "unitree_ros",
        "Unitree H2, 31 DoF, with a Unitree Dex5-1 hand on each wrist (left = mirrored right), 71 DoF"),
    "roboparty_rp1_rp_hand": RobotEntry(
        "humanoid", "implemented", None, "robots/roboparty_rp1_rp_hand.json", "roboparty_rp1",
        "RoboParty RP1, 28 DoF, with a RoboParty RP Hand (DH116S) on each wrist as the vendor's rp1_hand.urdf mounts "
        "them (the vendor's left hand), 40 DoF + 10 coupled finger joints"),
}

# Robots not supported yet; no files, no code.
TODO_ROBOTS: dict[str, str] = {
    "unitree_h1": "humanoid", "unitree_h1_2": "humanoid", "booster_t1": "humanoid",
    "fourier_n1": "humanoid", "fourier_gr3": "humanoid", "engineai_pm01": "humanoid", "kuavo_s45": "humanoid",
    "pnd_adam_lite": "humanoid", "agibot_a2": "humanoid", "galaxea_r1_pro": "humanoid",
    "unitree_dex3": "hand", "inspire_rh56": "hand", "allegro": "hand", "leap": "hand", "shadow": "hand",
    "robotiq_2f85": "gripper", "robotiq_3f": "gripper",
}

HUMAN_MODELS: dict[str, HumanModelEntry] = {
    "mano": HumanModelEntry("implemented", "hand", "body_models", "MANO right hand (MANO_RIGHT.pkl, searched in "
                            "$EMR_MANO_DIR or <data>/body_models)"),
    "smplx": HumanModelEntry("implemented", "body+hands", "body_models/smplx",
                             "SMPL-X body with MANO hands (searched in $EMR_BODY_MODELS_DIR or <data>/body_models)"),
    "soma": HumanModelEntry("implemented", "body+hands", None,
                            "SOMA body (NVIDIA SOMA-X) from SOMA-X .npz animations; the subject's rest pose is read "
                            "from the file (EMR conversions) or computed with the optional SOMA-X package"),
    "bvh": HumanModelEntry("todo", "skeleton", None, "BVH motion capture skeletons"),
}

TASKS: dict[str, TaskEntry] = {
    "dexterous": TaskEntry(
        "implemented", "extreme_motion_retargeting.tasks.dexterous",
        {("mano", "sharpa_wave"): "dexterous/mano_to_sharpa_wave.json",
         ("mano", "unitree_dex5"): "dexterous/mano_to_unitree_dex5.json",
         ("mano", "wuji_hand2"): "dexterous/mano_to_wuji_hand2.json",
         ("mano", "rp_hand"): "dexterous/mano_to_rp_hand.json"},
        "CARD-style contact-anchored hand retargeting on frax"),
    "locomotion": TaskEntry(
        "implemented", "extreme_motion_retargeting.tasks.locomotion",
        {("smplx", "unitree_g1"): "locomotion/smplx_to_unitree_g1.json",
         ("smplx", "unitree_h2"): "locomotion/smplx_to_unitree_h2.json",
         ("soma", "unitree_g1"): "locomotion/soma_to_unitree_g1.json",
         ("soma", "unitree_h2"): "locomotion/soma_to_unitree_h2.json",
         ("smplx", "agibot_a3"): "locomotion/smplx_to_agibot_a3.json",
         ("soma", "agibot_a3"): "locomotion/soma_to_agibot_a3.json",
         ("smplx", "agibot_x2"): "locomotion/smplx_to_agibot_x2.json",
         ("soma", "agibot_x2"): "locomotion/soma_to_agibot_x2.json",
         ("smplx", "booster_k1"): "locomotion/smplx_to_booster_k1.json",
         ("soma", "booster_k1"): "locomotion/soma_to_booster_k1.json",
         ("smplx", "tienkung"): "locomotion/smplx_to_tienkung.json",
         ("soma", "tienkung"): "locomotion/soma_to_tienkung.json",
         ("smplx", "roboparty_rp1"): "locomotion/smplx_to_roboparty_rp1.json",
         ("soma", "roboparty_rp1"): "locomotion/soma_to_roboparty_rp1.json"},
        "whole-body humanoid retargeting by config-driven frax differential IK"),
    "hoi": TaskEntry(
        "implemented", "extreme_motion_retargeting.tasks.hoi", {},
        "whole-body human-object interaction with a dexterous hand on each wrist (methods: tasks.hoi.METHODS)"),
}

# Dataset manifests shipped with the package (relative to the config root).
DATASET_MANIFESTS: dict[str, str] = {
    "grab": "datasets/grab_manifest.json",
}

# Small fitted parameters shipped as configs (relative to the config root).
THUMB_MAPS: dict[tuple[str, str], str] = {
    ("mano", "sharpa_wave"): "dexterous/thumb_maps/sharpa_wave_grab_s1.json",
    ("mano", "unitree_dex5"): "dexterous/thumb_maps/unitree_dex5_grab_s1.json",
    ("mano", "wuji_hand2"): "dexterous/thumb_maps/wuji_hand2_grab_s1.json",
    ("mano", "rp_hand"): "dexterous/thumb_maps/rp_hand_grab_s1.json",
}


def robot(name: str) -> RobotEntry:
    try:
        return ROBOTS[name]
    except KeyError:
        raise KeyError(f"unknown robot {name!r}; registered: {sorted(ROBOTS)}") from None


def task_config_path(task: str, human: str, robot_name: str) -> Path:
    """Path of the JSON config of ``task`` for ``human -> robot_name``."""
    return TASKS[task].config_path(human, robot_name)


def implemented(table: dict) -> list[str]:
    """Keys of a registry table whose entry has status ``"implemented"``."""
    return [k for k, v in table.items() if v.status == "implemented"]


__all__ = [
    "DATASET_MANIFESTS",
    "HUMAN_MODELS",
    "ROBOTS",
    "STATUSES",
    "TASKS",
    "THUMB_MAPS",
    "TODO_ROBOTS",
    "HumanModelEntry",
    "RobotEntry",
    "TaskEntry",
    "implemented",
    "robot",
    "task_config_path",
]
