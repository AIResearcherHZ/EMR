"""scripts/visualize/dexterous.py renders a stored run with the run's own robot hand: runs of
scripts/retarget/dexterous.py record the task config, not the robot name."""

from __future__ import annotations

import importlib.util

from extreme_motion_retargeting import params, paths


def _visualizer():
    spec = importlib.util.spec_from_file_location("emr_scripts_visualize_dexterous",
                                                  paths.REPO_ROOT / "scripts" / "visualize" / "dexterous.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_robot_follows_the_task_config():
    vis = _visualizer()
    for robot in ("sharpa_wave", "unitree_dex5", "wuji_hand2"):
        rel = paths.show_path(paths.resolve_repo_path(params.task_config_path("dexterous", "mano", robot)))
        assert vis.run_robot({"task_config": rel}) == robot
    assert vis.run_robot({"robot": "unitree_dex5", "task_config": "ignored.json"}) == "unitree_dex5"
    assert vis.run_robot({}) == "sharpa_wave"
