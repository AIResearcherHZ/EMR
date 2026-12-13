"""Registry of EMR: robots, end effectors, human models, tasks and their configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emr.paths import ASSETS_DIR, CONFIG_DIR, DATA_DIR

STATUSES: tuple[str, ...] = ("implemented", "planned", "todo")


@dataclass(frozen=True)
class RobotEntry:
    """A robot or end effector."""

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
    """A human motion representation."""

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


_HANDS = ("sharpa_wave", "unitree_dex5", "wuji_hand2", "rp_hand", "linker_hand_l20", "linker_hand_o6", "brainco_revo2")
_HUMANOIDS = (
    "unitree_g1",
    "unitree_h2",
    "agibot_a3",
    "agibot_x2",
    "booster_k1",
    "booster_t1",
    "tienkung",
    "roboparty_rp1",
    "limx_oli",
    "fourier_n1",
    "engineai_pm01",
    "engineai_t800",
    "unitree_r1",
    "unitree_r1_air",
)
# humanoids with a tuned parkour config (configs/parkour/parc_to_<robot>.json); the others follow the same recipe
_PARKOUR_HUMANOIDS = ("unitree_g1", "roboparty_rp1")
ROBOTS: dict[str, RobotEntry] = {
    "sharpa_wave": RobotEntry(
        "hand",
        "implemented",
        "robots/sharpa_wave/right_sharpa_wave.urdf",
        "robots/sharpa_wave.json",
        "sharpa_wave",
        "SHARPA Wave right hand, 22 DoF, tactile fingertip pads",
    ),
    "unitree_dex5": RobotEntry(
        "hand",
        "implemented",
        "robots/unitree_dex5_emr/Dex5-URDF-R/dex5_right_emr.urdf",
        "robots/unitree_dex5.json",
        "unitree_ros",
        "Unitree Dex5-1 right hand, 20 DoF (vendor URDF plus fingertip frames, scripts/setup/derive_dex5.py)",
    ),
    "wuji_hand2": RobotEntry(
        "hand",
        "implemented",
        "robots/wuji_hand2/urdf/right.urdf",
        "robots/wuji_hand2.json",
        "wuji_hand2",
        "Wuji Hand 2.2 right hand, 20 DoF, tactile fingertip sensor pads",
    ),
    "rp_hand": RobotEntry(
        "hand",
        "implemented",
        "robots/rp_hand_emr/DH116S-R000-A1/rp_hand_right_emr.urdf",
        "robots/rp_hand.json",
        "rp_hand",
        "RoboParty RP Hand (DH116S) right hand, 6 actuated DoF + 5 quadratic coupled joints "
        "(scripts/setup/derive_rp_hand.py)",
    ),
    "linker_hand_l20": RobotEntry(
        "hand",
        "implemented",
        "robots/linker_hand_l20_emr/right/linkerhand_l20_right_emr.urdf",
        "robots/linker_hand_l20.json",
        "linker_hand_l20",
        "LinkerBot Linker Hand L20 right hand, 16 actuated DoF + 5 linear mimic joints "
        "(scripts/setup/derive_linker_hand.py)",
    ),
    "linker_hand_o6": RobotEntry(
        "hand",
        "implemented",
        "robots/linker_hand_o6_emr/right/linkerhand_o6_right_emr.urdf",
        "robots/linker_hand_o6.json",
        "linker_hand_o6",
        "LinkerBot Linker Hand O6 right hand, 6 actuated DoF + 5 linear mimic joints "
        "(scripts/setup/derive_linker_hand.py)",
    ),
    "brainco_revo2": RobotEntry(
        "hand",
        "implemented",
        "robots/brainco_revo2_emr/revo2_right_hand_emr.urdf",
        "robots/brainco_revo2.json",
        "brainco_revo2",
        "BrainCo Revo2 right hand, 6 actuated DoF + 5 linear mimic joints, tactile fingertip pads "
        "(scripts/setup/derive_revo2.py)",
    ),
    "unitree_g1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/unitree_g1/g1_29dof_rev_1_0.urdf",
        "robots/unitree_g1.json",
        "unitree_ros",
        "Unitree G1, 29 DoF",
    ),
    "unitree_h2": RobotEntry(
        "humanoid",
        "implemented",
        "robots/unitree_h2/H2.urdf",
        "robots/unitree_h2.json",
        "unitree_ros",
        "Unitree H2, 31 DoF",
    ),
    "agibot_a3": RobotEntry(
        "humanoid",
        "implemented",
        "robots/agibot_a3/urdf/model.urdf",
        "robots/agibot_a3.json",
        "agibot_a3",
        "AgiBot Expedition A3, 31 DoF",
    ),
    "agibot_x2": RobotEntry(
        "humanoid",
        "implemented",
        "robots/agibot_x2/X2-Ultra.urdf",
        "robots/agibot_x2.json",
        "agibot_x2",
        "AgiBot Lingxi X2 Ultra, 31 DoF",
    ),
    "booster_k1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/booster_k1/K1_22dof.urdf",
        "robots/booster_k1.json",
        "booster_k1",
        "Booster Robotics K1, 22 DoF",
    ),
    "booster_t1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/booster_t1/T1_29dof.urdf",
        "robots/booster_t1.json",
        "booster_t1",
        "Booster Robotics T1, 29 DoF",
    ),
    "tienkung": RobotEntry(
        "humanoid",
        "implemented",
        "robots/tienkung/urdf/tiangong3_emr.urdf",
        "robots/tienkung.json",
        "tienkung",
        "X-Humanoid Tien Kung 3.0, 31 DoF",
    ),
    "limx_oli": RobotEntry(
        "humanoid",
        "implemented",
        "robots/limx_oli/urdf/HU_D04_01_emr.urdf",
        "robots/limx_oli.json",
        "limx_oli",
        "LimX Dynamics Oli, 31 DoF",
    ),
    "roboparty_rp1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/roboparty_rp1/urdf/rp1.urdf",
        "robots/roboparty_rp1.json",
        "roboparty_rp1",
        "RoboParty RP1, 28 DoF",
    ),
    "fourier_n1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/fourier_n1/urdf/N1_raw.urdf",
        "robots/fourier_n1.json",
        "fourier_n1",
        "Fourier N1, 23 DoF",
    ),
    "engineai_pm01": RobotEntry(
        "humanoid",
        "implemented",
        "robots/engineai_pm01/urdf/serial_pm01_edu_emr.urdf",
        "robots/engineai_pm01.json",
        "engineai_pm01",
        "EngineAI PM01 Edu, 24 DoF",
    ),
    "engineai_t800": RobotEntry(
        "humanoid",
        "implemented",
        "robots/engineai_t800/urdf/serial_t800_emr.urdf",
        "robots/engineai_t800.json",
        "engineai_t800",
        "EngineAI T800, 25 DoF",
    ),
    "unitree_r1": RobotEntry(
        "humanoid",
        "implemented",
        "robots/unitree_r1/R1.urdf",
        "robots/unitree_r1.json",
        "unitree_ros",
        "Unitree R1, 26 DoF",
    ),
    "unitree_r1_air": RobotEntry(
        "humanoid",
        "implemented",
        "robots/unitree_r1_air/R1_AIR.urdf",
        "robots/unitree_r1_air.json",
        "unitree_ros",
        "Unitree R1 Air, 20 DoF",
    ),
    "unitree_g1_sharpa_wave": RobotEntry(
        "humanoid",
        "implemented",
        None,
        "robots/unitree_g1_sharpa_wave.json",
        "unitree_ros",
        "Unitree G1 with SHARPA Wave hands, 73 DoF",
    ),
    "unitree_g1_dex5": RobotEntry(
        "humanoid",
        "implemented",
        None,
        "robots/unitree_g1_dex5.json",
        "unitree_ros",
        "Unitree G1 with Unitree Dex5-1 hands, 69 DoF",
    ),
    "unitree_h2_sharpa_wave": RobotEntry(
        "humanoid",
        "implemented",
        None,
        "robots/unitree_h2_sharpa_wave.json",
        "unitree_ros",
        "Unitree H2 with SHARPA Wave hands, 75 DoF",
    ),
    "unitree_h2_dex5": RobotEntry(
        "humanoid",
        "implemented",
        None,
        "robots/unitree_h2_dex5.json",
        "unitree_ros",
        "Unitree H2 with Unitree Dex5-1 hands, 71 DoF",
    ),
    "roboparty_rp1_rp_hand": RobotEntry(
        "humanoid",
        "implemented",
        None,
        "robots/roboparty_rp1_rp_hand.json",
        "roboparty_rp1",
        "RoboParty RP1 with RoboParty RP Hands, 40 DoF + 10 coupled joints",
    ),
}
TODO_ROBOTS: dict[str, str] = {
    "unitree_h1": "humanoid",
    "unitree_h1_2": "humanoid",
    "fourier_gr3": "humanoid",
    "kuavo_s45": "humanoid",
    "pnd_adam_lite": "humanoid",
    "agibot_a2": "humanoid",
    "galaxea_r1_pro": "humanoid",
    "unitree_dex3": "hand",
    "inspire_rh56": "hand",
    "allegro": "hand",
    "leap": "hand",
    "shadow": "hand",
    "robotiq_2f85": "gripper",
    "robotiq_3f": "gripper",
}
HUMAN_MODELS: dict[str, HumanModelEntry] = {
    "mano": HumanModelEntry("implemented", "hand", "body_models", "MANO right hand (MANO_RIGHT.pkl)"),
    "smplx": HumanModelEntry("implemented", "body+hands", "body_models/smplx", "SMPL-X body with MANO hands"),
    "soma": HumanModelEntry("implemented", "body+hands", None, "SOMA body (NVIDIA SOMA-X) from .npz animations"),
    "bvh": HumanModelEntry("todo", "skeleton", None, "BVH motion capture skeletons"),
    "parc": HumanModelEntry(
        "implemented", "body", None, "PARC humanoid (15 rigid bodies) of PARC MS parkour clips with terrain"
    ),
}
TASKS: dict[str, TaskEntry] = {
    "dexterous": TaskEntry(
        "implemented",
        "emr.tasks.dexterous",
        {("mano", h): f"dexterous/mano_to_{h}.json" for h in _HANDS},
        "CARD-style contact-anchored hand retargeting on frax",
    ),
    "locomotion": TaskEntry(
        "implemented",
        "emr.tasks.locomotion",
        {(m, r): f"locomotion/{m}_to_{r}.json" for r in _HUMANOIDS for m in ("smplx", "soma")},
        "whole-body humanoid retargeting by config-driven frax differential IK",
    ),
    "hoi": TaskEntry(
        "implemented",
        "emr.tasks.hoi",
        {},
        "whole-body human-object interaction with a dexterous hand on each wrist",
    ),
    "parkour": TaskEntry(
        "implemented",
        "emr.tasks.parkour",
        {("parc", r): f"parkour/parc_to_{r}.json" for r in _PARKOUR_HUMANOIDS},
        "terrain-aware humanoid parkour retargeting (global spatiotemporal trajectory optimization)",
    ),
}
DATASET_MANIFESTS: dict[str, str] = {"grab": "datasets/grab_manifest.json"}
THUMB_MAPS: dict[tuple[str, str], str] = {("mano", h): f"dexterous/thumb_maps/{h}_grab_s1.json" for h in _HANDS}


def robot(name: str) -> RobotEntry:
    """The registry entry of a robot; KeyError naming the registered robots when unknown."""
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
