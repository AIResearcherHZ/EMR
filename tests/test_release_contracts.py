"""The 0.1.x contract, frozen at 0.1.9: the robot registry, the public Python API, the flags of the user CLIs,
the SHA-256 pins of the vendor robot models (and their licences in docs/ASSETS.md), the shipped configs named in
docs/ASSETS.md, and the two copies of the agent skill. Needs no robot assets and no datasets.

A change that breaks one of these tests breaks a user of the 0.1.x line: add, do not rename or remove.
"""

from __future__ import annotations

import filecmp
import fnmatch
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest
import yaml

from emr import params, paths

REPO = paths.REPO_ROOT
CONFIGS = paths.CONFIG_DIR
HUMANOIDS = (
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
)
HANDS = ("sharpa_wave", "unitree_dex5", "wuji_hand2", "rp_hand", "linker_hand_l20", "linker_hand_o6")
HOI_COMBOS = (
    "unitree_g1_sharpa_wave",
    "unitree_g1_dex5",
    "unitree_h2_sharpa_wave",
    "unitree_h2_dex5",
    "roboparty_rp1_rp_hand",
)
UNSPECIFIED_GROUPS = ("roboparty_rp1", "rp_hand", "engineai_pm01", "engineai_t800")


# --------------------------------------------------------------------------- registry


def test_registry_has_the_23_implemented_robots():
    """The 0.1.9 robots (12 humanoids, 6 hands and 5 HOI humanoids with hands) stay implemented, a later release
    may add robots; every implemented robot's config file exists."""
    from emr.tasks.hoi import DECOUPLED_ROBOTS, HOI_ROBOTS

    frozen = set(HUMANOIDS) | set(HANDS) | set(HOI_COMBOS)
    keys = params.implemented(params.ROBOTS)
    assert len(keys) >= 23
    assert set(keys) >= frozen
    assert tuple(HOI_ROBOTS) == HOI_COMBOS
    assert set(DECOUPLED_ROBOTS) == {"unitree_g1_sharpa_wave", "roboparty_rp1_rp_hand"}
    for key in keys:
        entry = params.ROBOTS[key]
        if key in frozen:
            assert entry.kind == ("hand" if key in HANDS else "humanoid"), key
        assert entry.config and (CONFIGS / entry.config).is_file(), (key, entry.config)


# --------------------------------------------------------------------------- Python API

API = {
    "emr.tasks.locomotion": (
        "LocomotionRetargeter",
        "LocomotionResult",
        "LocomotionConfig",
        "load_locomotion_config",
        "HumanMotion",
        "FrameSpec",
    ),
    # the offline dexterous retargeter is DexterousPipeline (there is no DexterousRetargeter)
    "emr.tasks.dexterous": (
        "DexterousPipeline",
        "retarget_clip",
        "FraxSettings",
        "load_task_config",
        "SolverConfig",
    ),
    "emr.tasks.teleop": (
        "LocomotionTeleopRetargeter",
        "DexterousTeleopRetargeter",
        "LocomotionTeleopConfig",
        "DexterousTeleopConfig",
        "SHIPPED_LOCOMOTION_ROBOTS",
        "SHIPPED_DEXTEROUS_ROBOTS",
        "HAND_KEYPOINT_SPECS",
    ),
    "emr.tasks.hoi": (
        "HOIRetargeter",
        "HOIInput",
        "HOIResult",
        "ObjectPart",
        "METHODS",
        "get_method",
        "register_method",
        "HOI_ROBOTS",
        "DECOUPLED_ROBOTS",
        "DEFAULT_ROBOT",
    ),
    "emr.tasks.mano_opt": (
        "ManoOptSettings",
        "ManoOptResult",
        "ManoOptimizer",
        "optimize_mano",
        "optimize_episode",
        "evaluate_mano_opt",
        "load_clip",
        "load_generic",
        "own_side",
        "mirrored_form",
    ),
    "emr.robots": ("RobotConfig", "RobotHand"),
    "emr.robots.humanoid": ("HumanoidConfig",),
    "emr.params": ("ROBOTS", "RobotEntry", "implemented", "robot", "task_config_path"),
    "emr.paths": (
        "ASSETS_DIR",
        "DATA_DIR",
        "CACHE_DIR",
        "OUTPUTS_DIR",
        "CONFIG_DIR",
        "REPO_ROOT",
        "resolve_repo_path",
        "resolve_data_path",
        "show_path",
    ),
}


@pytest.mark.parametrize("module", sorted(API))
def test_public_names_resolve(module):
    mod = importlib.import_module(module)
    for name in API[module]:
        assert getattr(mod, name, None) is not None, f"{module}.{name}"


def test_hoi_methods_and_the_two_stage_alias():
    from emr.tasks.hoi import METHODS, get_method

    assert {"hand_first", "hand_first_fast", "two_stage", "arch_b", "decoupled"} <= set(METHODS)
    assert (
        METHODS["arch_b"] == METHODS["two_stage"] == "emr.tasks.hoi.two_stage:TwoStagePipeline"
    )
    assert get_method("arch_b") is get_method("two_stage")


def test_teleop_tables():
    from emr.tasks.teleop import (
        HAND_KEYPOINT_SPECS,
        SHIPPED_DEXTEROUS_ROBOTS,
        SHIPPED_LOCOMOTION_ROBOTS,
    )

    # the 0.1.9 humanoids stay first, in order; a later release may append humanoids (add, do not rename or remove)
    assert tuple(SHIPPED_LOCOMOTION_ROBOTS)[: len(HUMANOIDS)] == HUMANOIDS
    assert tuple(SHIPPED_DEXTEROUS_ROBOTS)[:4] == ("sharpa_wave", "unitree_dex5", "linker_hand_l20", "linker_hand_o6")
    # Wuji Hand 2.2: keypoint spec, offline only (docs/TELEOP.md); RP Hand: shipped in teleop
    assert {"wuji_hand2", "rp_hand"} <= set(HAND_KEYPOINT_SPECS)


# --------------------------------------------------------------------------- CLIs

ALL_GROUPS = {
    "sharpa_wave",
    "unitree_ros",
    "wuji_hand2",
    "agibot_a3",
    "booster_k1",
    "booster_t1",
    "agibot_x2",
    "tienkung",
    "limx_oli",
    "roboparty_rp1",
    "fourier_n1",
    "rp_hand",
    "engineai_pm01",
    "engineai_t800",
    "linker_hand_l20",
    "linker_hand_o6",
}
VIDEO_FLAGS = dict.fromkeys(
    (
        "--run-dir",
        "--out-dir",
        "--methods",
        "--clips",
        "--grab-root",
        "--arctic-root",
        "--oakink2-root",
        "--oakink2-manifest",
        "--mano-dir",
        "--jobs",
        "--threads",
        "--device",
        "--width",
        "--height",
        "--fov",
        "--speed",
        "--max-frames",
        "--concat",
    )
)
# script -> {long flag: its choices (None: free value or switch)}; a 0.1.x release may add flags and choices
FROZEN_CLIS: dict[str, dict[str, set[str] | None]] = {
    "retarget/locomotion.py": dict.fromkeys(
        (
            "--robot",
            "--motion",
            "--grab",
            "--grab-root",
            "--grab-fps",
            "--config",
            "--out-dir",
            "--self-collision",
            "--no-self-collision",
            "--no-floor",
            "--spheres",
            "--devices",
            "--bucket",
            "--max-frames",
            "--body-models",
        )
    ),
    "retarget/dexterous.py": {
        **dict.fromkeys(
            (
                "--grab-root",
                "--arctic-root",
                "--oakink2-root",
                "--mano-dir",
                "--manifest",
                "--rebuild-manifest",
                "--clips",
                "--num-clips",
                "--subjects",
                "--min-contact-s",
                "--fps",
                "--contact-pad-s",
                "--max-frames",
                "--frax-set",
                "--task-config",
                "--thumb-map",
                "--proximity-threshold",
                "--no-anchor-cache",
                "--threads",
                "--no-resume",
                "--out-dir",
                "--tag",
                "--object-parts",
                "--object-max-planes",
                "--fix-penetration",
                "--no-score",
                "--pair-rounds",
                "--pair-margin-mm",
                "--pair-weight",
                "--fast-prep",
                "--queue",
            )
        ),
        "--dataset": {"grab", "arctic", "oakink2"},
        "--robot": set(HANDS),
        "--methods": {"contact_frax", "contact_surface", "contact_surface_strict", "interaction_mesh"},
        "--hand-template": {"auto", "subject", "mean"},
        "--anchor-source": {"mesh", "keypoints"},
        "--sides": {"right", "left"},
        "--crop": {"contact", "none"},
        "--pen-fill": {"cavity", "none"},
        "--onset-sync-mode": {"first", "last"},
        "--order": {"manifest", "object"},
    },
    "retarget/hoi.py": {
        **dict.fromkeys(
            (
                "--robot",
                "--method",
                "--clips",
                "--out-dir",
                "--tag",
                "--object-parts",
                "--arctic-parts",
                "--humoto-parts",
                "--set",
                "--max-frames",
                "--cores",
                "--clips-per-process",
                "--overwrite",
            )
        ),
        "--hand-template": {"auto", "subject", "mean"},
    },
    "teleop/locomotion.py": {
        **dict.fromkeys(
            (
                "--omit-root-pos",
                "--motion",
                "--grab",
                "--lafan1",
                "--synthetic",
                "--grab-root",
                "--body-models",
                "--ee-pos-weight",
                "--ee-rot-weight",
                "--substeps",
                "--gain",
                "--fps",
                "--max-frames",
                "--self-collision",
                "--no-self-collision",
                "--no-floor",
                "--compare-offline",
                "--out-dir",
            )
        ),
        "--robot": set(HUMANOIDS),
        "--mode": {"full", "five_point", "four_point"},
    },
    "teleop/dexterous.py": {
        **dict.fromkeys(
            (
                "--bimanual",
                "--npz",
                "--clip",
                "--synthetic",
                "--dataset-root",
                "--mano-dir",
                "--max-frames",
                "--fps",
                "--sqp-iters",
                "--pinch-weight",
                "--out-dir",
            )
        ),
        "--robot": {"sharpa_wave", "unitree_dex5", "linker_hand_l20", "linker_hand_o6"},
        "--input-mode": {"keypoints", "mano"},
        "--side": {"right", "left"},
        "--dataset": {"grab", "arctic", "oakink2"},
    },
    "eval/locomotion.py": dict.fromkeys(("--run", "--out", "--clips", "--body-models", "--title", "--reference-dir")),
    "eval/hoi.py": dict.fromkeys(
        (
            "--run",
            "--clips",
            "--out",
            "--groups",
            "--by-tag",
            "--metrics",
            "--no-f1",
            "--overwrite",
            "--floating-ref",
            "--allow-scaled-object",
            "--cores",
        )
    ),
    "eval/compare_dexterous_runs.py": dict.fromkeys(("--run", "--subset", "--objective", "--thumb-map", "--out")),
    "visualize/locomotion.py": dict.fromkeys(
        (
            "--result",
            "--out",
            "--start",
            "--frames",
            "--stride",
            "--human",
            "--collision",
            "--width",
            "--height",
            "--body-models",
        )
    ),
    "visualize/dexterous.py": VIDEO_FLAGS,
    "visualize/dexterous_bimanual.py": VIDEO_FLAGS,
    "visualize/hoi.py": dict.fromkeys(
        (
            "--result",
            "--out",
            "--start",
            "--frames",
            "--stride",
            "--width",
            "--height",
            "--distance",
            "--collision",
            "--still",
        )
    ),
    "visualize/hoi_compare.py": dict.fromkeys(
        (
            "--clips",
            "--run",
            "--out",
            "--stride",
            "--width",
            "--height",
            "--distance",
            "--close",
            "--single-view",
            "--sheet-only",
            "--sheet-frames",
            "--sheet-scale",
            "--still",
            "--cores",
            "--memory-max",
            "--overwrite",
        )
    ),
    "optimize/mano.py": {
        "--dataset": {"grab", "arctic", "oakink2"},
        **dict.fromkeys(("--clips", "--limit", "--root", "--manifest", "--bimanual", "--fps")),
        "--crop": {"contact", "none"},
        **dict.fromkeys(("--mano-npz", "--object-mesh", "--object-poses", "--out")),
        "--side": {"right", "left"},
        **dict.fromkeys(("--mano-dir", "--out-dir", "--set", "--processes", "--eval", "--render", "--overwrite")),
    },
    "setup/check_env.py": {"--json": None},
    "setup/fetch_assets.py": {
        "--groups": ALL_GROUPS,
        "--link-from": None,
        "--no-download": None,
        "--force": None,
        "--check": None,
    },
    "setup/derive_dex5.py": {"--src": None, "--dst": None},
    "setup/derive_rp_hand.py": {"--src": None, "--dst": None},
    "setup/derive_linker_hand.py": {"--models": {"l20", "o6"}},
}


def help_flags(text: str) -> dict[str, set[str] | None]:
    """Long flags of an argparse ``--help`` and their ``{a,b}`` choices."""
    flags: dict[str, set[str] | None] = {}
    for flag, choices in re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)(?: \{([^}]*)\})?", text):
        if choices:
            flags[flag] = set(choices.split(","))
        else:
            flags.setdefault(flag, None)
    return flags


@pytest.mark.parametrize("script", sorted(FROZEN_CLIS))
def test_user_cli_help_keeps_its_flags(script):
    env = {**os.environ, "COLUMNS": "200", "PYTHONPATH": str(REPO)}
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), "--help"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    found = help_flags(proc.stdout)
    for flag, choices in FROZEN_CLIS[script].items():
        assert flag in found, f"{script}: {flag} is gone"
        if choices is not None:
            assert found[flag] is not None and choices <= found[flag], f"{script} {flag}: {found[flag]} lacks {choices}"


# --------------------------------------------------------------------------- vendor models: pins and licences


@pytest.fixture(scope="module")
def fetch():
    spec = importlib.util.spec_from_file_location(
        "emr_contract_fetch_assets", REPO / "scripts" / "setup" / "fetch_assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def model_refs() -> set[str]:
    """Every robot model file (``.urdf`` / ``.xml``) the robot configs name, relative to the assets root."""
    refs: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, str) and node.endswith((".urdf", ".xml")):
            refs.add(node.split(":", 1)[1] if node.startswith("assets:") else node)

    for path in sorted((CONFIGS / "robots").glob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")))
    return refs


def test_every_asset_group_is_pinned(fetch):
    assert set(fetch.GROUPS) >= ALL_GROUPS
    assert set(fetch.CHECKSUMS) == set(fetch.GROUPS)
    for group, pins in fetch.CHECKSUMS.items():
        assert pins, group
        for rel, digest in pins.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (group, rel)
            assert rel.startswith("robots/") and not os.path.isabs(rel), rel
            # the pinned file lies in a folder of its own group
            assert any(rel.startswith(dst + "/") for dst in fetch.GROUPS[group].items), (group, rel)
    for key in params.implemented(params.ROBOTS):
        assert params.ROBOTS[key].asset in fetch.CHECKSUMS, key


def test_every_vendor_model_the_configs_name_is_pinned(fetch):
    """Vendor files are pinned; the ``*_emr`` files written by fetch_assets.py and the derive scripts are not."""
    pinned = {rel for pins in fetch.CHECKSUMS.values() for rel in pins}
    refs = model_refs()
    assert len(refs) >= 25
    vendor = {rel for rel in refs if "_emr" not in rel}
    assert vendor <= pinned, sorted(vendor - pinned)


def test_collision_sets_were_fitted_on_the_pinned_models(fetch):
    pinned = {rel: digest for pins in fetch.CHECKSUMS.values() for rel, digest in pins.items()}
    checked = 0
    for path in sorted((CONFIGS / "robots" / "collision").glob("*.yml")):
        meta = yaml.safe_load(path.read_text(encoding="utf-8")).get("meta", {})
        source = meta.get("source_model")
        if not source:
            continue
        rel = source.split(":", 1)[1] if source.startswith("assets:") else source
        if rel in pinned:
            assert meta.get("source_model_sha256") == pinned[rel], path.name
            checked += 1
    assert checked >= 20


def test_licences_match_docs_assets(fetch):
    assert (
        fetch.LICENSE_UNSPECIFIED == "unspecified (upstream repo has no LICENSE file; user responsible for compliance)"
    )
    for group in UNSPECIFIED_GROUPS:
        assert fetch.GROUPS[group].license == fetch.LICENSE_UNSPECIFIED, group
    rows = {}
    for line in (REPO / "docs" / "ASSETS.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if line.startswith("| `robots/") and len(cells) == 6 and re.fullmatch(r"`[0-9a-f]{40}`", cells[3]):
            rows[cells[0].strip("`").rstrip("/")] = (cells[3].strip("`"), cells[4])
    for group in fetch.GROUPS.values():
        for dst in group.items:
            assert rows.get(dst) == (group.commit, group.license), dst


# --------------------------------------------------------------------------- docs and the agent skill


def expand_braces(token: str) -> list[str]:
    match = re.search(r"\{([^{}]*)\}", token)
    if not match:
        return [token]
    return [
        x
        for alt in match.group(1).split(",")
        for x in expand_braces(token[: match.start()] + alt + token[match.end() :])
    ]


def test_docs_assets_names_every_shipped_config():
    """Every file under configs/robots, configs/locomotion and configs/dexterous is named in docs/ASSETS.md, as a
    path, a ``{a,b}`` / ``*`` pattern, or ``<robot>`` with the robots of the same table row or paragraph; and every
    config file of the shipped-configs table exists."""
    text = (REPO / "docs" / "ASSETS.md").read_text(encoding="utf-8")
    blocks, current = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            blocks.append([line])
        elif line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    blocks.append(current)
    table_rows = text.split("## Shipped with the package", 1)[1].split("\n## ", 1)[0].splitlines()
    patterns, in_table = set(), set()
    for block in blocks:
        tokens = [e for tok in re.findall(r"`([^`]+)`", " ".join(block)) for e in expand_braces(tok)]
        robots = {t[:-5].rsplit("/", 1)[-1] for t in tokens if t.endswith(".json")} | {
            t for t in tokens if t in params.ROBOTS
        }
        named = {tok.replace("<robot>", r) for tok in tokens if "<robot>" in tok for r in robots}
        named |= {tok for tok in tokens if "<robot>" not in tok}
        patterns |= named
        in_table |= named if block[0] in table_rows else set()
    files = sorted(
        p.relative_to(CONFIGS).as_posix()
        for sub in ("robots", "locomotion", "dexterous")
        for p in (CONFIGS / sub).rglob("*")
        if p.is_file()
    )
    assert len(files) >= 100
    missing = [f for f in files if not any(fnmatch.fnmatchcase(f, pat) for pat in patterns)]
    assert not missing, missing
    shipped = sorted(n for n in in_table if re.fullmatch(r"[\w/*]+\.(json|yml)", n))
    stale = [n for n in shipped if not any(CONFIGS.glob(n))]
    assert len(shipped) >= 100 and not stale, stale


def test_agent_skill_copies_are_byte_identical():
    a, b = REPO / ".agents" / "skills" / "emr", REPO / ".claude" / "skills" / "emr"
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert files_a == files_b and files_a
    _, mismatch, errors = filecmp.cmpfiles(a, b, files_a, shallow=False)
    assert not mismatch and not errors, mismatch + errors
    skill = (a / "SKILL.md").read_text(encoding="utf-8")
    assert "`two_stage`" in skill and "`arch_b`" in skill
    assert "downstream/" not in skill
