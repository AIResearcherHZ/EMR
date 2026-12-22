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

import emr
from emr import params, paths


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
                                                 "engineai_pm01", "engineai_t800", "unitree_r1", "unitree_r1_air",
                                                 "unitree_g1_sharpa_wave", "unitree_g1_dex5", "unitree_h2_sharpa_wave",
                                                 "unitree_h2_dex5", "roboparty_rp1_rp_hand"]
    assert params.implemented(params.TASKS) == ["dexterous", "locomotion", "hoi", "parkour"]
    assert params.implemented(params.HUMAN_MODELS) == ["mano", "smplx", "soma", "parc"]
    assert not set(params.TODO_ROBOTS) & set(params.ROBOTS)


def test_robot_config_is_the_registry_config():
    from emr.robots.config import resolve_config_path

    assert resolve_config_path("sharpa_wave") == params.ROBOTS["sharpa_wave"].config_path


def test_import_does_not_pull_in_cem_torch_or_jax():
    """``import emr`` (and its registry, the task packages' configs) imports
    neither torch nor JAX, and
    no module of the package implements CARD's CEM (EMR uses CARD's objective, not its solver)."""
    code = ("import sys, emr, emr.params, "
            "emr.tasks.dexterous, emr.solvers, "
            "emr.tasks.locomotion, emr.human.body; "
            "print(int('torch' in sys.modules), int('jax' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]
    names = [m.name for m in pkgutil.walk_packages(emr.__path__, "emr.")]
    assert not [n for n in names if "cem" in n.rsplit(".", 1)[-1] or "baseline" in n or ".control" in n]
    assert importlib.util.find_spec("card") is None and importlib.util.find_spec("dexret") is None
    # The frax solver module and the setup import without any CEM symbol.
    from emr.tasks.dexterous import setup, solver

    for mod in (setup, solver):
        assert not [k for k in vars(mod) if "CEM" in k or k == "CardRetargeter"]


def test_task_config_json_matches_the_dataclass_defaults():
    from emr.tasks.dexterous.config import (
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
    from emr.tasks.dexterous.thumb_map import ThumbAffineMap

    path = paths.CONFIG_DIR / params.THUMB_MAPS[("mano", "sharpa_wave")]
    m = ThumbAffineMap.load(path)
    assert m.A.shape == (5, 12) and m.b.shape == (5,) and len(m.joint_names) == 5
    assert "x_min" in m.meta and "train_clips" in m.meta
    for suffix in (".json", ".npz"):
        back = ThumbAffineMap.load(m.save(tmp_path / f"map{suffix}"))
        assert back.A.tobytes() == m.A.tobytes() and back.b.tobytes() == m.b.tobytes()
        assert back.joint_names == m.joint_names and back.meta == m.meta


def test_grab_manifest_is_shipped():
    from emr.datasets.grab import read_manifest
    from emr.eval.grab_bench import DEFAULT_MANIFEST

    seqs = read_manifest(DEFAULT_MANIFEST)
    assert len(seqs) == 100 and len(set(seqs)) == 100 and all(s.startswith("s1/") and s.endswith(".npz") for s in seqs)
    dev = json.loads((paths.CONFIG_DIR / "datasets" / "grab_dev22.json").read_text(encoding="utf-8"))
    assert len(dev) == 22


def bare_env(**variables: str) -> dict[str, str]:
    """``variables``, an empty ``PATH`` and the one variable a Windows Python cannot start without
    (``SYSTEMROOT``, absent elsewhere)."""
    return {**{k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}, "PATH": "", **variables}


def test_roots_are_configurable(tmp_path):
    code = ("from emr import paths as p; "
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
    mod = importlib.import_module("emr.tasks.hoi")
    solver = mod.HOIRetargeter("unitree_g1", hands={"right": "unitree_dex5"})
    x = mod.HOIInput("smplx", 30.0, None, {}, np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((2, 4, 4)))
    assert x.num_frames == 2
    with pytest.raises(NotImplementedError):
        solver.retarget(x)


def test_locomotion_configs_are_registered():
    from emr.tasks.locomotion import load_locomotion_config

    for (human, robot), rel in params.TASKS["locomotion"].configs.items():
        cfg = load_locomotion_config(human, robot)
        assert cfg.human_model == human and cfg.robot == robot and cfg.path == rel
        assert params.ROBOTS[robot].kind == "humanoid" and params.ROBOTS[robot].status == "implemented"


def test_parkour_configs_are_registered():
    from emr.tasks.parkour import load_parkour_config

    for (human, robot), rel in params.TASKS["parkour"].configs.items():
        cfg = load_parkour_config(human, robot)
        assert cfg.human_model == human and cfg.robot == robot and cfg.path == rel
        assert params.ROBOTS[robot].kind == "humanoid" and params.ROBOTS[robot].status == "implemented"


def test_hoi_methods_resolve():
    """Every registered HOI method entry point (including compatibility shims) must resolve."""
    from emr.tasks import hoi

    assert hoi.METHODS
    for name in sorted(hoi.METHODS):
        cls = hoi.get_method(name)
        assert isinstance(cls, type), f"HOI method {name!r} resolved to non-class {cls!r}"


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
    copies are identical, SKILL.md has its frontmatter, and every file, folder and class it names exists.

    A backticked path resolves against the repository, ``src/`` (``emr/...``), ``scripts/`` or a package its
    section heading names; a bare module name against any file of ``src/`` or ``scripts/``. The run-time roots
    (``assets/``, ``cache/``, ``outputs/``) and ``<placeholder>`` paths are not checked."""
    import re

    codex, claude = paths.REPO_ROOT / ".agents" / "skills" / "emr", paths.REPO_ROOT / ".claude" / "skills" / "emr"
    files = sorted(p.relative_to(codex) for p in codex.rglob("*") if p.is_file())
    assert files and files == sorted(p.relative_to(claude) for p in claude.rglob("*") if p.is_file())
    for rel in files:
        assert (codex / rel).read_bytes() == (claude / rel).read_bytes(), rel
    skill = (codex / "SKILL.md").read_text(encoding="utf-8")
    assert re.match(r"---\nname: emr\ndescription: .+\n---\n", skill)

    repo, src, scripts = paths.REPO_ROOT, paths.REPO_ROOT / "src", paths.REPO_ROOT / "scripts"
    sources = [*src.rglob("*.py"), *scripts.rglob("*.py")]
    defined = re.compile(r"(?m)^(?:class (\w+)|(\w+) = )")
    classes = {name for p in sources for match in defined.findall(p.read_text("utf-8")) for name in match}

    def expand(token: str) -> list[str]:
        if not (m := re.search(r"\{([^{}]*)\}", token)):
            return [token]
        return [x for alt in m.group(1).split(",") for x in expand(token[: m.start()] + alt + token[m.end() :])]

    def exists(base, rel: str) -> bool:
        return any(base.glob(rel.rstrip("/"))) if "*" in rel else (base / rel).exists()

    missing, checked = [], 0
    for rel in files:
        text = re.sub(r"```.*?```", "", (codex / rel).read_text(encoding="utf-8"), flags=re.S)
        sections: list = []
        for line in text.splitlines():
            if line.startswith("#"):
                sections = [src / t for t in re.findall(r"`(emr/[\w/]+/)`", line)]
            for token in re.findall(r"`([^`\s<]+)`", line):
                if re.fullmatch(r"[A-Z][a-z0-9]+[A-Z]\w*", token):
                    checked += 1
                    missing += [] if token in classes else [f"{rel}: class {token}"]
                    continue
                runtime = token.startswith(("assets/", "cache/", "outputs/"))
                if runtime or not re.search(r"\.py$" if "/" not in token else r"\.(py|md|json|yml)$|/$", token):
                    continue
                for name in expand(token):
                    checked += 1
                    bases = [repo, src, src / "emr", scripts, *sections] if "/" in name else sections
                    bare = "/" not in name and any(p.match(name) for p in sources)
                    missing += [] if bare or any(exists(b, name) for b in bases) else [f"{rel}: {name}"]
    assert checked > 100 and not missing, "\n".join(missing)


def test_source_file_naming_conventions():
    """Mechanical file and directory naming gate for src/emr, scripts, and tests:
    - package modules and directories are lowercase snake_case;
    - scripts are lowercase snake_case (leading digits allowed, e.g. 100style_*);
    - test modules under tests/ are test_<snake_case>.py (or conftest.py / _helper.py)."""
    import re

    pkg_file = re.compile(r"^(__init__|_?[a-z][a-z0-9_]*)$")
    pkg_dir = re.compile(r"^[a-z][a-z0-9_]*$")
    script_file = re.compile(r"^(__init__|_?[a-z0-9][a-z0-9_]*)$")
    test_file = re.compile(r"^(__init__|conftest|_[a-z0-9_]+|test_[a-z0-9_]+)$")

    src_root = paths.REPO_ROOT / "src" / "emr"
    bad_dirs = [
        p.relative_to(paths.REPO_ROOT).as_posix()
        for p in sorted(src_root.rglob("*"))
        if p.is_dir() and p.name != "__pycache__" and not pkg_dir.match(p.name)
    ]
    bad_pkg = [
        p.relative_to(paths.REPO_ROOT).as_posix()
        for p in sorted(src_root.rglob("*.py"))
        if not pkg_file.match(p.stem)
    ]
    bad_scripts = [
        p.relative_to(paths.REPO_ROOT).as_posix()
        for p in sorted((paths.REPO_ROOT / "scripts").rglob("*.py"))
        if not script_file.match(p.stem)
    ]
    bad_tests = [
        p.relative_to(paths.REPO_ROOT).as_posix()
        for p in sorted((paths.REPO_ROOT / "tests").rglob("*.py"))
        if not test_file.match(p.stem)
    ]
    assert not bad_dirs, f"non-snake_case package dirs: {bad_dirs}"
    assert not bad_pkg, f"non-snake_case package modules: {bad_pkg}"
    assert not bad_scripts, f"non-snake_case script files: {bad_scripts}"
    assert not bad_tests, f"non-conforming test files: {bad_tests}"


def test_no_versioned_filenames_in_repo():
    """Forbid version numbers in tracked/non-ignored repository filenames and generated cache names.

    Version metadata belongs inside file contents, headers, or comments (e.g. ``pack_version``
    in NPZ metadata or ``config_version`` in JSON), never in filenames such as ``foo_v2.py``,
    ``v018_demo.gif``, or ``scaler_v6.json``.
    """
    import re
    import shutil

    version_token = re.compile(r"(^|[._\-])v\d+([._\-]|$)", re.IGNORECASE)
    scanned_roots = ("src", "scripts", "tests", "docs", ".github", ".agents", ".claude")
    skip_dirs = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

    rel_paths: list[Path]
    if (paths.REPO_ROOT / ".git").exists() and shutil.which("git"):
        out = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=paths.REPO_ROOT,
            text=True,
        )
        rel_paths = [Path(line) for line in out.splitlines() if line]
    else:
        rel_paths = [p.relative_to(paths.REPO_ROOT) for p in sorted(paths.REPO_ROOT.iterdir()) if p.is_file()]
        for root_name in scanned_roots:
            root = paths.REPO_ROOT / root_name
            if not root.is_dir():
                continue
            for p in sorted(root.rglob("*")):
                if any(part in skip_dirs for part in p.parts):
                    continue
                if p.is_file():
                    rel_paths.append(p.relative_to(paths.REPO_ROOT))

    bad_files: list[str] = []
    for rel in rel_paths:
        for part in rel.parts:
            stem = Path(part).stem if part == rel.name else part
            if version_token.search(part) or version_token.search(stem):
                bad_files.append(rel.as_posix())
                break
    assert not bad_files, f"versioned filenames are forbidden (keep version inside file content): {bad_files}"

    # Generated HOI robot cache filenames must not carry a version suffix either.
    hoi_src = (paths.REPO_ROOT / "src" / "emr" / "robots" / "hoi_robot.py").read_text(encoding="utf-8")
    assert ".pack_v" not in hoi_src and "PACK_VERSION" in hoi_src


def test_task_and_layer_dependency_dag():
    """Enforce architectural boundaries mechanically:
    - core foundation packages (geometry, human, solvers, contact) never import tasks, eval, or vis;
    - tasks obey an explicit acyclic dependency DAG (locomotion & dexterous are leaves)."""
    import ast

    src_root = paths.REPO_ROOT / "src" / "emr"
    core_pkgs = {"geometry", "human", "solvers", "contact"}
    upper_pkgs = ("emr.tasks", "emr.eval", "emr.vis")
    allowed_task_deps: dict[str, set[str]] = {
        "locomotion": set(),
        "dexterous": set(),
        "parkour": {"locomotion"},
        "hoi": {"locomotion", "dexterous"},
        "mano_opt": {"dexterous"},
        "teleop": {"locomotion", "dexterous"},
    }

    core_violations: list[tuple[str, str]] = []
    task_violations: list[tuple[str, str]] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root)
        parts = rel.parts
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)

        if parts[0] in core_pkgs:
            for mod in imported:
                if mod.startswith(upper_pkgs):
                    core_violations.append((rel.as_posix(), mod))

        if len(parts) >= 3 and parts[0] == "tasks":
            task = parts[1]
            assert task in allowed_task_deps, f"register task {task!r} in allowed_task_deps"
            allowed = allowed_task_deps[task]
            for mod in imported:
                if mod.startswith("emr.tasks."):
                    dep = mod.split(".")[2]
                    if dep != task and dep not in allowed:
                        task_violations.append((rel.as_posix(), mod))

    assert not core_violations, f"core layer imports upper layers: {core_violations}"
    assert not task_violations, f"disallowed cross-task imports: {task_violations}"


