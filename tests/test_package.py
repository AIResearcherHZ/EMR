"""Package-level checks: registry (params.py), roots (paths.py), shipped configs, task interfaces and
what importing the package pulls in."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import extreme_motion_retargeting as emr
from extreme_motion_retargeting import params, paths


def test_registry_points_to_existing_configs():
    for name, entry in params.ROBOTS.items():
        assert entry.status in params.STATUSES, name
        if entry.status == "implemented":
            assert entry.config is not None and entry.config_path.is_file(), name
        if entry.config is not None:
            assert not Path(entry.config).is_absolute() and entry.config_path.is_file(), name
        if entry.model is not None:
            assert not Path(entry.model).is_absolute(), name
    for name, entry in params.HUMAN_MODELS.items():
        assert entry.status in params.STATUSES, name
        assert entry.model is None or not Path(entry.model).is_absolute(), name
    for task, entry in params.TASKS.items():
        assert entry.status in params.STATUSES, task
        importlib.import_module(entry.module)
        for (human, robot), rel in entry.configs.items():
            assert human in params.HUMAN_MODELS and robot in params.ROBOTS, (task, human, robot)
            assert not Path(rel).is_absolute() and entry.config_path(human, robot).is_file(), (task, human, robot)
    for table in (params.DATASET_MANIFESTS, params.THUMB_MAPS):
        for rel in table.values():
            assert not Path(rel).is_absolute() and (paths.CONFIG_DIR / rel).is_file(), rel
    assert params.implemented(params.ROBOTS) == ["sharpa_wave", "unitree_dex5", "wuji_hand2", "rp_hand",
                                                 "linker_hand_l20", "linker_hand_o6", "brainco_revo2",
                                                 "unitree_g1", "unitree_h2", "agibot_a3", "agibot_x2", "booster_k1",
                                                 "booster_t1", "tienkung", "limx_oli", "roboparty_rp1", "fourier_n1",
                                                 "engineai_pm01", "engineai_t800",
                                                 "unitree_g1_sharpa_wave", "unitree_g1_dex5", "unitree_h2_sharpa_wave",
                                                 "unitree_h2_dex5", "roboparty_rp1_rp_hand"]
    assert params.implemented(params.TASKS) == ["dexterous", "locomotion", "hoi"]
    assert params.implemented(params.HUMAN_MODELS) == ["mano", "smplx", "soma"]
    assert not set(params.TODO_ROBOTS) & set(params.ROBOTS)


def test_robot_config_is_the_registry_config():
    from extreme_motion_retargeting.robots.config import resolve_config_path

    assert resolve_config_path("sharpa_wave") == params.ROBOTS["sharpa_wave"].config_path


def test_import_does_not_pull_in_cem_torch_or_jax():
    """``import extreme_motion_retargeting`` (and its registry, the task packages' configs) imports
    neither torch nor JAX, and
    no module of the package implements CARD's CEM (EMR uses CARD's objective, not its solver)."""
    code = ("import sys, extreme_motion_retargeting, extreme_motion_retargeting.params, "
            "extreme_motion_retargeting.tasks.dexterous, extreme_motion_retargeting.solvers, "
            "extreme_motion_retargeting.tasks.locomotion, extreme_motion_retargeting.human.body; "
            "print(int('torch' in sys.modules), int('jax' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]
    names = [m.name for m in pkgutil.walk_packages(emr.__path__, "extreme_motion_retargeting.")]
    assert not [n for n in names if "cem" in n.rsplit(".", 1)[-1] or "baseline" in n or ".control" in n]
    assert importlib.util.find_spec("card") is None and importlib.util.find_spec("dexret") is None
    # The frax solver module and the setup import without any CEM symbol.
    from extreme_motion_retargeting.tasks.dexterous import setup, solver

    for mod in (setup, solver):
        assert not [k for k in vars(mod) if "CEM" in k or k == "CardRetargeter"]


def test_task_config_json_matches_the_dataclass_defaults():
    from extreme_motion_retargeting.tasks.dexterous.config import (
        FRAX_VARIANTS,
        SolverConfig,
        frax_settings,
        load_task_config,
    )

    path = params.task_config_path("dexterous", "mano", "sharpa_wave")
    task = load_task_config(path)
    thumb = (paths.CONFIG_DIR / params.THUMB_MAPS[("mano", "sharpa_wave")]).relative_to(paths.REPO_ROOT).as_posix()
    # EMR's two departures from CARD Tab. 5 (the dataclass defaults): finger self-collision and joint smoothness
    assert task.objective == SolverConfig(init_thumb_map=thumb).replace(w_self=45.0, w_theta=1000.0)
    assert set(task.frax) == set(FRAX_VARIANTS) and task.default_variant == "fast"
    for v in FRAX_VARIANTS:
        assert task.settings(v) == frax_settings(v)
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(SolverConfig)}
    assert set(raw["objective"]) | {"init_thumb_map", "m_self_mm"} == fields


def test_shipped_thumb_map_loads_exactly(tmp_path):
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap

    path = paths.CONFIG_DIR / params.THUMB_MAPS[("mano", "sharpa_wave")]
    m = ThumbAffineMap.load(path)
    assert m.A.shape == (5, 12) and m.b.shape == (5,) and len(m.joint_names) == 5
    assert "x_min" in m.meta and "train_clips" in m.meta
    for suffix in (".json", ".npz"):
        back = ThumbAffineMap.load(m.save(tmp_path / f"map{suffix}"))
        assert back.A.tobytes() == m.A.tobytes() and back.b.tobytes() == m.b.tobytes()
        assert back.joint_names == m.joint_names and back.meta == m.meta


def test_grab_manifest_is_shipped():
    from extreme_motion_retargeting.datasets.grab import read_manifest
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST

    seqs = read_manifest(DEFAULT_MANIFEST)
    assert len(seqs) == 100 and len(set(seqs)) == 100 and all(s.startswith("s1/") and s.endswith(".npz") for s in seqs)
    dev = json.loads((paths.CONFIG_DIR / "datasets" / "grab_dev22.json").read_text(encoding="utf-8"))
    assert len(dev) == 22


def bare_env(**variables: str) -> dict[str, str]:
    """``variables``, an empty ``PATH`` and the one variable a Windows Python cannot start without
    (``SYSTEMROOT``, absent elsewhere)."""
    return {**{k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}, "PATH": "", **variables}


def test_roots_are_configurable(tmp_path):
    code = ("from extreme_motion_retargeting import paths as p; "
            "print(p.ASSETS_DIR, p.DATA_DIR, p.CACHE_DIR, p.OUTPUTS_DIR, p.default_grab_dir(), p.default_mano_dir(), "
            "sep='|')")
    env = bare_env(EMR_ASSETS_DIR=str(tmp_path / "a"), EMR_DATA_DIR="rel_data", EMR_CACHE_DIR=str(tmp_path / "c"),
                   EMR_OUTPUTS_DIR=str(tmp_path / "o"), EMR_GRAB_DIR=str(tmp_path / "g"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    a, d, c, o, g, m = out.stdout.strip().split("|")
    assert (a, c, o, g) == (str(tmp_path / "a"), str(tmp_path / "c"), str(tmp_path / "o"), str(tmp_path / "g"))
    assert d == str(paths.REPO_ROOT / "rel_data") and m == str(paths.REPO_ROOT / "rel_data" / "body_models")
    defaults = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                              env=bare_env()).stdout.strip().split("|")
    assert defaults[:4] == [str(paths.REPO_ROOT / n) for n in ("assets", "data", "cache", "outputs")]


def test_hoi_retargeter_interface():
    """The HOI task's shared base (tests/test_hoi_base.py has the rest): only the HOI robot is built."""
    mod = importlib.import_module("extreme_motion_retargeting.tasks.hoi")
    solver = mod.HOIRetargeter("unitree_g1", hands={"right": "unitree_dex5"})
    x = mod.HOIInput("smplx", 30.0, None, {}, np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((2, 4, 4)))
    assert x.num_frames == 2
    with pytest.raises(NotImplementedError):
        solver.retarget(x)


def test_locomotion_configs_are_registered():
    from extreme_motion_retargeting.tasks.locomotion import load_locomotion_config

    for (human, robot), rel in params.TASKS["locomotion"].configs.items():
        cfg = load_locomotion_config(human, robot)
        assert cfg.human_model == human and cfg.robot == robot and cfg.path == rel
        assert params.ROBOTS[robot].kind == "humanoid" and params.ROBOTS[robot].status == "implemented"


def test_resolve_data_path_finds_the_task_layout(tmp_path, monkeypatch):
    """Names and stored paths from before the raw_datasets / datasets layout still resolve."""
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    (tmp_path / "datasets" / "locomotion" / "lafan1_soma").mkdir(parents=True)
    (tmp_path / "datasets" / "locomotion" / "lafan1_soma" / "clip.npz").write_bytes(b"")
    (tmp_path / "raw_datasets" / "dexterous" / "grab" / "s1").mkdir(parents=True)
    (tmp_path / "body_models").mkdir()
    loco = tmp_path / "datasets" / "locomotion" / "lafan1_soma"
    assert paths.resolve_data_path("lafan1_soma") == loco
    assert paths.resolve_data_path("lafan1_soma/clip.npz") == loco / "clip.npz"
    assert paths.resolve_data_path("datasets/locomotion/lafan1_soma") == loco
    assert paths.resolve_data_path("grab/s1") == tmp_path / "raw_datasets" / "dexterous" / "grab" / "s1"
    assert paths.resolve_data_path("body_models") == tmp_path / "body_models"
    assert paths.resolve_data_path("missing/clip.npz") == tmp_path / "missing" / "clip.npz"
    assert paths.default_grab_dir() == tmp_path / "raw_datasets" / "dexterous" / "grab"


def test_agent_skill_copies_match_and_name_existing_files():
    """The project skill ships twice, for Codex (.agents/skills) and Claude Code (.claude/skills): the two
    copies are identical, SKILL.md has its frontmatter, and every script / doc path it names exists."""
    import re

    codex, claude = paths.REPO_ROOT / ".agents" / "skills" / "emr", paths.REPO_ROOT / ".claude" / "skills" / "emr"
    files = sorted(p.relative_to(codex) for p in codex.rglob("*") if p.is_file())
    assert files and files == sorted(p.relative_to(claude) for p in claude.rglob("*") if p.is_file())
    for rel in files:
        assert (codex / rel).read_bytes() == (claude / rel).read_bytes(), rel
    skill = (codex / "SKILL.md").read_text(encoding="utf-8")
    assert re.match(r"---\nname: emr\ndescription: .+\n---\n", skill)
    text = "\n".join((codex / rel).read_text(encoding="utf-8") for rel in files)
    named = set(re.findall(r"(?:scripts|docs)/[\w./-]+\.(?:py|md)", text))
    assert named and not [p for p in named if not (paths.REPO_ROOT / p).is_file()]

