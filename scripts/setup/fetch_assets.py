"""Fetch the robot assets EMR uses into the assets root (``EMR_ASSETS_DIR``, default ``assets/``).

Assets are not tracked by git. Every asset group is pinned to an upstream commit (see docs/ASSETS.md):

* ``sharpa_wave``: SHARPA Wave right and left hands from sharpa-robotics/sharpa-urdf-usd-xml
  (``wave_01/right_sharpa_wave``, ``wave_01/left_sharpa_wave``; each URDF and the meshes it
  references) -> ``robots/sharpa_wave`` (right) and ``robots/sharpa_wave/left``.
* ``unitree_ros``: Unitree G1, H2 and the Dex5-1 right hand from unitreerobotics/unitree_ros
  (sparse checkout of ``robots/g1_description``, ``robots/h2_description`` and
  ``robots/dexterous_hand_description/dex5_1``) -> ``robots/unitree_g1``,
  ``robots/unitree_h2``, ``robots/unitree_dex5``.
* ``wuji_hand2``: Wuji Hand 2.2 right and left hands from wuji-technology/wuji-description
  (``hand2/hand2_2/body``; right and left URDFs and the meshes they reference) -> ``robots/wuji_hand2``.
* ``agibot_a3``: AgiBot Expedition A3 (P1.0, 31 DoF) from AgibotTech/A3-A3U-robot-model
  (sparse checkout of ``a3_p1d0`` and ``LICENSE.txt``) -> ``robots/agibot_a3``.
* ``booster_k1``: Booster Robotics K1 (22 DoF) from BoosterRobotics/booster_assets
  (sparse checkout of ``robots/K1``) -> ``robots/booster_k1``.
* ``booster_t1``: Booster Robotics T1 (29 DoF variant ``T1_29dof.urdf``, 7-DoF arms) from
  BoosterRobotics/booster_assets (sparse checkout of ``robots/T1``) -> ``robots/booster_t1``.
* ``agibot_x2``: AgiBot Lingxi X2 Ultra (new version, 31 DoF) from AgibotTech/agibot_x2_urdf
  (sparse checkout of ``X2_URDF-v1.4.0`` and ``LICENSE``) -> ``robots/agibot_x2``.
* ``tienkung``: X-Humanoid Tien Kung 3.0 (``tiangong3`` V3, 31 DoF) from Open-X-Humanoid/TienKung_URDF
  (sparse checkout of ``tiangong3_urdf`` and ``licence``) -> ``robots/tienkung``, plus
  ``urdf/tiangong3_emr.urdf``: the vendor URDF with its ``package://`` mesh URIs made relative and
  the meshes MuJoCo cannot load (over 200k triangles) or that are slow to render vertex-clustered
  into ``meshes_emr/``.
* ``limx_oli``: LimX Dynamics Oli (``HU_D04_01``, 31 DoF) from limxdynamics/humanoid-description
  (sparse checkout of ``HU_D04_description/{urdf,meshes,xml}`` and ``LICENSE``; the USD files are
  skipped) -> ``robots/limx_oli``, plus ``urdf/HU_D04_01_emr.urdf``: the vendor URDF with its
  ``package://HU_D04_description/`` mesh URIs made relative (``../``); kinematics unchanged.
* ``roboparty_rp1``: RoboParty RP1 humanoid (28 DoF body ``urdf/rp1.urdf``, plus ``rp1_hand.urdf``,
  MJCF and meshes) from Roboparty/rp1_description -> ``robots/roboparty_rp1``.
* ``fourier_n1``: Fourier N1 (23 DoF: 12 leg, 1 waist, 10 arm) from FFTAI/Wiki-GRx-MJCF (branch
  ``FourierN1``; sparse checkout of ``models/N1``: ``urdf/N1_raw.urdf``, its STL meshes and MJCF, plus
  ``LICENSE``) -> ``robots/fourier_n1``.
* ``rp_hand``: RoboParty RP Hand (DH116S, 6 active DoF + 5 mimic joints per hand) from
  Roboparty/rp_dexhand (pinned repository metadata plus the SHA-256-verified
  ``DH116S_URDF_MJCF_Files_2026_4_9.7z`` release archive) -> ``robots/rp_hand``
  (derive ``robots/rp_hand_emr`` with ``scripts/setup/derive_rp_hand.py``).
* ``engineai_pm01``: EngineAI PM01 Edu (v2, ``serial_pm01_edu.urdf``, 24 DoF) from
  engineai-robotics/engineai_robotics_description (sparse checkout of ``pm01_edu`` and the README;
  the repository has no licence file) -> ``robots/engineai_pm01``, plus ``urdf/serial_pm01_edu_emr.urdf``.
* ``engineai_t800``: EngineAI T800 (v1.1, ``serial_t800.urdf``, 25 DoF, serial ankles) from the same
  repository (``t800``) -> ``robots/engineai_t800``, plus ``urdf/serial_t800_emr.urdf``. Both derived
  URDFs point the vendor's ``package://resource/robot/<model>/meshes/*.dae`` URIs (MuJoCo reads no
  COLLADA) at the same-named Wavefront ``../meshes/*.obj`` the vendor ships next to them (the other
  mesh files at ``../meshes/``), give every link its visual mesh as collision geometry instead of the
  vendor's coarse spheres, cylinders and boxes, and drop the 2 cm marker spheres drawn at the foot frames;
  kinematics, inertias and limits are unchanged.
* ``linker_hand_l20``, ``linker_hand_o6``: LinkerBot Linker Hand L20 (16 active DoF + 5 linear mimic
  joints per hand) and O6 (6 active DoF + 5 linear mimic joints) right and left hands from
  linker-bot/linkerhand-urdf (sparse checkout of ``L20`` / ``O6`` and ``LICENSE``) ->
  ``robots/linker_hand_l20``, ``robots/linker_hand_o6`` (derive ``robots/linker_hand_{l20,o6}_emr``
  with ``scripts/setup/derive_linker_hand.py``).

Instead of downloading, ``--link-from DIR`` reuses a local copy through relative symlinks (on Windows
without the symlink privilege: directory junctions, else copies): ``DIR`` is either an assets root laid
out like ours (``DIR/robots/sharpa_wave``, e.g. another checkout's ``assets/``) or a unitree_ros checkout
(``DIR/robots/g1_description``). Several ``--link-from`` may be given; a group found in one of them is
linked, the others are downloaded (unless ``--no-download``). Existing entries are left alone unless
``--force``.

``--check`` then verifies the SHA-256 of every pinned vendor model file (``CHECKSUMS``) of the requested
groups and exits 1 when a file is missing or differs, or when a group has no pin. Linked copies get no
``SOURCE.txt``, so for them the checksums are the provenance check: a copy at another commit fails it.

Examples::

    uv run python scripts/setup/fetch_assets.py                                  # download everything
    uv run python scripts/setup/fetch_assets.py --link-from ../other_project/assets \\
        --link-from ../unitree_ros --no-download                           # reuse local copies
    uv run python scripts/setup/fetch_assets.py --groups sharpa_wave --check     # verify checksums
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from extreme_motion_retargeting._platform import link_or_copy, remove_entry
from extreme_motion_retargeting.paths import ASSETS_DIR, show_path


@dataclass(frozen=True)
class Group:
    repo: str
    commit: str
    license: str
    # destination (relative to the assets root) -> source path inside the upstream repository
    items: dict[str, str]


# The licence of the groups whose upstream repository grants none (RoboParty RP1, RP Hand, EngineAI PM01 / T800).
# The models are fetched from the pinned commit for local use and are not redistributed with EMR; docs/ASSETS.md and
# README.md use the same words.
LICENSE_UNSPECIFIED = "unspecified (upstream repo has no LICENSE file; user responsible for compliance)"

GROUPS: dict[str, Group] = {
    "sharpa_wave": Group(
        "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml", "0d19cac602f46456b819e4b6a2c09a74982c9a3e",
        "Apache-2.0", {"robots/sharpa_wave": "wave_01/right_sharpa_wave"}),
    "unitree_ros": Group(
        "https://github.com/unitreerobotics/unitree_ros", "38a9b00ecbff0b70e85a7627eb9c65db9a2341f7",
        "BSD-3-Clause",
        {"robots/unitree_g1": "robots/g1_description", "robots/unitree_h2": "robots/h2_description",
         "robots/unitree_dex5": "robots/dexterous_hand_description/dex5_1"}),
    "wuji_hand2": Group(
        "https://github.com/wuji-technology/wuji-description", "829c9aa27cb12c3a49d5b8d63c9869dd8f656702",
        "MIT", {"robots/wuji_hand2": "hand2/hand2_2/body"}),
    "agibot_a3": Group(
        "https://github.com/AgibotTech/A3-A3U-robot-model", "4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77",
        "MulanPSL-2.0", {"robots/agibot_a3": "a3_p1d0"}),
    "booster_k1": Group(
        "https://github.com/BoosterRobotics/booster_assets", "12a97516f57469078707afb587a5f84c1cb110d1",
        "BSD-3-Clause", {"robots/booster_k1": "robots/K1"}),
    "booster_t1": Group(
        "https://github.com/BoosterRobotics/booster_assets", "12a97516f57469078707afb587a5f84c1cb110d1",
        "BSD-3-Clause", {"robots/booster_t1": "robots/T1"}),
    "agibot_x2": Group(
        "https://github.com/AgibotTech/agibot_x2_urdf", "575cc6b988f976c23550e0db85aa1e5475d3652d",
        "MulanPSL-2.0", {"robots/agibot_x2": "X2_URDF-v1.4.0"}),
    "tienkung": Group(
        "https://github.com/Open-X-Humanoid/TienKung_URDF", "d9f04ec2b950ba1c4858923f2f5621e4727a5ac2",
        "OpenAtom Open Hardware License 1.0", {"robots/tienkung": "tiangong3_urdf"}),
    "limx_oli": Group(
        "https://github.com/limxdynamics/humanoid-description", "cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30",
        "Apache-2.0", {"robots/limx_oli": "HU_D04_description"}),
    "roboparty_rp1": Group(
        "https://github.com/Roboparty/rp1_description", "7b7d807e52cbec23f22f36444ed3129f082d76ca",
        LICENSE_UNSPECIFIED, {"robots/roboparty_rp1": "."}),
    "fourier_n1": Group(
        "https://github.com/FFTAI/Wiki-GRx-MJCF", "3079af890e8db4d243e5729abfa9860ecf7487f6",
        "Apache-2.0", {"robots/fourier_n1": "models/N1"}),
    "rp_hand": Group(
        "https://github.com/Roboparty/rp_dexhand", "338b53f0aeecff21e72ac2a6a76d45c74dfab9bb",
        LICENSE_UNSPECIFIED, {"robots/rp_hand": "DH116S_URDF_MJCF_Files_2026_4_9"}),
    "engineai_pm01": Group(
        "https://github.com/engineai-robotics/engineai_robotics_description",
        "c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e", LICENSE_UNSPECIFIED, {"robots/engineai_pm01": "pm01_edu"}),
    "engineai_t800": Group(
        "https://github.com/engineai-robotics/engineai_robotics_description",
        "c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e", LICENSE_UNSPECIFIED, {"robots/engineai_t800": "t800"}),
    "linker_hand_l20": Group(
        "https://github.com/linker-bot/linkerhand-urdf", "49f26021b0a91ff5c33150df22970c07bb548672",
        "Apache-2.0", {"robots/linker_hand_l20": "L20"}),
    "linker_hand_o6": Group(
        "https://github.com/linker-bot/linkerhand-urdf", "49f26021b0a91ff5c33150df22970c07bb548672",
        "Apache-2.0", {"robots/linker_hand_o6": "O6"}),
}

# SHA-256 of single vendor files, kept under their earlier names (CHECKSUMS below is the complete list).
SHARPA_URDF_SHA256 = "7a9ab7f824482d23765b2da40b7e96fc605e7e70eda4615a5ca51fea88afb845"
WUJI_HAND2_URDF_SHA256 = "9ad34330b2fd30b4d4d192ecd4d8a52e80fa266c938d0d51e9fe454267c42d86"
RP1_URDF_SHA256 = "a3e366ab03e1a0262dca1a239ca57daada00bc7dd009a9a65361769480ff2b6b"
LIMX_OLI_URDF_SHA256 = "22c63e28c172bb0ceefc5ca24686dc34b8ae902b334ec5ffbe8ee69203675cd6"
FOURIER_N1_URDF_SHA256 = "840ba94283ca7791035930a73802371791e5f327704d8a5f115dc19b388dbb82"
ENGINEAI_PM01_URDF_SHA256 = "2ed567fcad7c312266df4599fa7c945c553d69da35033ef91fd4222c25745164"
ENGINEAI_T800_URDF_SHA256 = "9be27e1d774559cbfcfe15ea96f9be885092aed82d4c61e829e84c2868a57505"
RP_HAND_ARCHIVE_URL = (
    "https://github.com/Roboparty/rp_dexhand/releases/download/resources-2026.10.05/"
    "DH116S_URDF_MJCF_Files_2026_4_9.7z"
)
RP_HAND_ARCHIVE_SHA256 = "8143715828fe7196ff2906aee25f929c1b5b15127d6b6c45c66fd93e60560617"
RP_HAND_URDF_SHA256 = "48e52920e836e771518846aed2619719885ba8c428358991cd405473413c7fdb"
# T1_29dof.urdf at the pinned booster_assets commit: the model the T1 collision sets were fitted to (their
# source_model_sha256).
BOOSTER_T1_URDF_SHA256 = "e2bb70467a5b7685a47fe79d406a396cb06a4551623e5e24f97e031206e938ea"
# Linker Hand right URDFs (linker-bot/linkerhand-urdf at the pinned commit).
LINKER_HAND_URDF_SHA256 = {
    "linker_hand_l20": ("right/linkerhand_l20_right.urdf",
                        "171c28116fe6f1e7b885fd5cf046044c4367c7d0b8036ab4743946cc8e619b9a"),
    "linker_hand_o6": ("right/linkerhand_o6_right.urdf",
                       "6ad8cca6ff8a385086eb3b805cd9c8df3b05ee96edfcc8b6ab92fc6ce0ce1838"),
}

# SHA-256 of every vendor model file EMR reads, per asset group, at the pinned commit: the URDF / MJCF the robot
# configs name (solver, evaluation and collision-fitting models) and the vendor files the derive scripts read
# (both hands). `--check` verifies all of them, so a --link-from copy at another commit is caught. Each digest
# equals the upstream git blob at the group's commit (RP Hand: the files of the SHA-256-pinned release archive),
# and where a shipped collision set records `source_model_sha256` it equals that too. Derived files (the
# `*_emr.urdf` written by this script, the `*_emr/` folders of the derive scripts) are not pinned. Not pinned
# either: the SHARPA Wave left hand (`robots/sharpa_wave/left/`), which a `--link-from` copy from before the
# left hand was fetched lacks; the canonical fetch at the pinned commit has
# left/left_sharpa_wave.urdf 4cf9fcf07a4545b538995c6c17aaf1a5768e61541b11b1cc385026da3626bad8.
CHECKSUMS: dict[str, dict[str, str]] = {
    "sharpa_wave": {"robots/sharpa_wave/right_sharpa_wave.urdf": SHARPA_URDF_SHA256},
    "unitree_ros": {
        "robots/unitree_g1/g1_29dof_rev_1_0.urdf": "c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8",
        "robots/unitree_g1/g1_29dof_rev_1_0.xml": "165fa7a5275745e45fa25e1bc78010c1055d81bb81c013b3c7bc8b9347a3b9c3",
        "robots/unitree_h2/H2.urdf": "32866f6f2dae8ed79dc622b015160f4f8fc018ce266ce4f84322084ddc741401",
        "robots/unitree_h2/H2_loop.xml": "399284179c4b7067b82cc5dc910b832936f35c0d7981dc8954897251f731e458",
        "robots/unitree_dex5/Dex5-URDF-R/Dex5-URDF-R.urdf":
            "c675dddac38629e02a0f0ce09a034d21fef873aa061fbfdb7eb941dc2b096238",
        "robots/unitree_dex5/Dex5-URDF-L/Dex5-URDF-L.urdf":
            "5506071edd18c2112c7bb76056406bcf351e5f575fd5bbed78778d83bc06be48",
    },
    "wuji_hand2": {
        "robots/wuji_hand2/urdf/right.urdf": WUJI_HAND2_URDF_SHA256,
        "robots/wuji_hand2/urdf/left.urdf": "1980c678724637c7241d2cf68eeafc74011864718f8723e5ba4ddcc99724186a",
    },
    "agibot_a3": {
        "robots/agibot_a3/urdf/model.urdf": "8d0e4b4da983d0329a3fb8beb6cdaec983624a7833313ae9525278335bf80f16",
        "robots/agibot_a3/mjcf/a3_p1d0.xml": "30f9c7358c9da4de1c3697618de53cc2e9d17ec915c3a96a06399fd2ab8b8e6e",
    },
    "booster_k1": {
        "robots/booster_k1/K1_22dof.urdf": "834e17faf4681e5fcae116130a9da6d81b696c7f8278b95f281cec0551ca6124",
        "robots/booster_k1/K1_22dof.xml": "1f1a1cdd451f777600c66fc30ad8d7537198ee7bc51f8ed20d67a51b5001a651",
    },
    "booster_t1": {"robots/booster_t1/T1_29dof.urdf": BOOSTER_T1_URDF_SHA256},
    "agibot_x2": {
        "robots/agibot_x2/X2-Ultra.urdf": "5973626d3639968daf48c688609d032d6dc73490ef63834c172481a112e33c60",
        "robots/agibot_x2/X2-Ultra.xml": "20119fc61f43812daf2e72182a5c9e3b255f274e2e8da4c91c429f203093b292",
    },
    "tienkung": {
        "robots/tienkung/urdf/tiangong3.urdf": "6c020e464ba99f765bc069f6caf4ef6105362a4a1b2a0d0013e0e1d7bd0f8ebe",
    },
    "limx_oli": {
        "robots/limx_oli/urdf/HU_D04_01.urdf": LIMX_OLI_URDF_SHA256,
        "robots/limx_oli/xml/HU_D04_01.xml": "143c49ba04d9335c23a9d5bc8974a4023bde851e2eb27e8fc6a7c8e20e089ab9",
    },
    "roboparty_rp1": {
        "robots/roboparty_rp1/urdf/rp1.urdf": RP1_URDF_SHA256,
        "robots/roboparty_rp1/mjcf/robot.xml": "7f441b8f4a59bfab9449067b73b8244a755522beb11007e7ee558b08e173a2e3",
    },
    "fourier_n1": {
        "robots/fourier_n1/urdf/N1_raw.urdf": FOURIER_N1_URDF_SHA256,
        "robots/fourier_n1/scene/N1_raw_refine.xml": "8571a321802678ff1dfce49579aaa6875b0cde85fad59e905f2346b546265371",
    },
    "rp_hand": {
        "robots/rp_hand/DH116S-R000-A1/urdf/DH116S-R000-A1.urdf": RP_HAND_URDF_SHA256,
        "robots/rp_hand/DH116S-L000-A1/urdf/DH116S-L000-A1.urdf":
            "deccaef771224a09901d297888662308f62d1713057f5d8d2071a1196c0f8d7f",
    },
    "engineai_pm01": {"robots/engineai_pm01/urdf/serial_pm01_edu.urdf": ENGINEAI_PM01_URDF_SHA256},
    "engineai_t800": {"robots/engineai_t800/urdf/serial_t800.urdf": ENGINEAI_T800_URDF_SHA256},
    "linker_hand_l20": {
        f"robots/linker_hand_l20/{LINKER_HAND_URDF_SHA256['linker_hand_l20'][0]}": LINKER_HAND_URDF_SHA256["linker_hand_l20"][1],
        "robots/linker_hand_l20/left/linkerhand_l20_left.urdf":
            "2c29f77a892d026ad92dfba6a61b3c5b70e90784c4a6dabdc09503f7f0209e3e",
    },
    "linker_hand_o6": {
        f"robots/linker_hand_o6/{LINKER_HAND_URDF_SHA256['linker_hand_o6'][0]}": LINKER_HAND_URDF_SHA256["linker_hand_o6"][1],
        "robots/linker_hand_o6/left/linkerhand_o6_left.urdf":
            "e1e42ccd1ff55a28153acb025046f42d810ac97367f7bbfdaebe042d01cd75ba",
    },
}


def run(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, encoding="utf-8").stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link_asset(target: Path, link: Path, force: bool) -> None:
    """``link -> target`` as a relative symlink, or a junction or copy where Windows cannot make one."""
    mode = link_or_copy(target, link, force=force)
    name = link.relative_to(ASSETS_DIR).as_posix()
    if mode == "kept":
        print(f"  kept {name} (exists; --force replaces it)")
    else:
        print(f"  {mode} {name} -> {Path(os.readlink(link)).as_posix() if mode == 'symlink' else show_path(target)}")


def find_local(group: str, sources: list[Path]) -> dict[str, Path] | None:
    """Local copies of every item of ``group`` in one of ``sources`` (assets-root or upstream layout)."""
    g = GROUPS[group]
    for src in sources:
        found = {}
        for dst, up in g.items.items():
            for cand in (src / dst, src / up):
                if cand.exists():
                    found[dst] = cand
                    break
        if len(found) == len(g.items):
            if group == "unitree_ros" and (src / ".git").exists():
                head = run(["git", "-C", str(src), "rev-parse", "HEAD"])
                if head != g.commit:
                    print(f"  note: {src.name} is at {head[:12]}, docs/ASSETS.md pins {g.commit[:12]}")
            return found
    return None


def download_sharpa(dst_root: Path, force: bool) -> None:
    g = GROUPS["sharpa_wave"]
    dst = dst_root / "robots" / "sharpa_wave"
    if dst.exists() and not force:
        print("  keep robots/sharpa_wave (exists; --force replaces it)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", g.repo, str(src)])
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        remove_entry(dst)
        # The right hand at the top (as before), the left hand in left/ (same mesh file names).
        for side, out in (("right", dst), ("left", dst / "left")):
            hand = src / "wave_01" / f"{side}_sharpa_wave"
            urdf = hand / f"{side}_sharpa_wave.urdf"
            (out / "meshes").mkdir(parents=True)
            shutil.copy2(urdf, out / urdf.name)
            for mesh in sorted(set(re.findall(r'meshes/[^"]*', urdf.read_text(encoding="utf-8")))):
                shutil.copy2(hand / mesh, out / mesh)
        for name in ("LICENSE.txt", "NOTICE.txt"):
            shutil.copy2(src / name, dst / name)
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} (wave_01/right_sharpa_wave, wave_01/left_sharpa_wave)\n"
        f"Commit: {g.commit}\nLicense: {g.license} (see LICENSE.txt, NOTICE.txt)\n"
        "Only the meshes referenced by right_sharpa_wave.urdf and left_sharpa_wave.urdf are kept.\n", encoding="utf-8")
    print("  fetched robots/sharpa_wave")


# The Tien Kung 3.0 URDF names its meshes package://tiangong3_0_V2_urdf/meshes/<name>.STL (full CAD
# resolution, up to 323k triangles; MuJoCo's STL reader accepts at most 200k). The derived copy
# points each mesh at ../meshes/ (relative to urdf/) so frax, MuJoCo and the fitting scripts resolve
# it without a ROS package path, except the meshes over TIENKUNG_MAX_FACES triangles: those point at
# ../meshes_emr/, a vertex-clustered copy (grid cell grown from 0.5 mm by 1.25x until the mesh fits;
# deterministic, numpy only). Kinematics, inertias and limits are unchanged.
TIENKUNG_URDF = "urdf/tiangong3.urdf"
TIENKUNG_EMR_URDF = "urdf/tiangong3_emr.urdf"
TIENKUNG_PACKAGE_PREFIX = "package://tiangong3_0_V2_urdf/"
TIENKUNG_MAX_FACES = 40000


def _stl_triangles(path: Path):
    import numpy as np

    raw = path.read_bytes()
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    if len(raw) != 84 + 50 * n:
        raise RuntimeError(f"{path.name}: not a binary STL")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw, rec, count=n, offset=84)["v"].astype(np.float64)  # [F, 3, 3]


def _cluster_mesh(tri, max_faces: int):
    """Vertex clustering on a grid anchored at the mesh frame origin: (triangles [F', 3, 3], cell)."""
    import numpy as np

    pts = tri.reshape(-1, 3)
    cell = 0.0005
    while True:
        _, inv = np.unique(np.floor(pts / cell).astype(np.int64), axis=0, return_inverse=True)
        ids = inv.reshape(-1, 3)
        ids = ids[(ids[:, 0] != ids[:, 1]) & (ids[:, 1] != ids[:, 2]) & (ids[:, 0] != ids[:, 2])]
        _, first = np.unique(np.sort(ids, axis=1), axis=0, return_index=True)
        ids = ids[np.sort(first)]
        if len(ids) <= max_faces:
            break
        cell *= 1.25
    count = np.bincount(inv)
    rep = np.stack([np.bincount(inv, weights=pts[:, k]) for k in range(3)], axis=1) / count[:, None]
    return rep[ids], cell


def _write_stl(path: Path, tri, header: str) -> None:
    import numpy as np

    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tri
    path.write_bytes(header.encode()[:80].ljust(80, b" ") + np.uint32(len(tri)).tobytes() + rec.tobytes())


def derive_tienkung_urdf(dst: Path) -> list[str]:
    text = (dst / TIENKUNG_URDF).read_text(encoding="utf-8")
    if TIENKUNG_PACKAGE_PREFIX not in text:
        raise RuntimeError(f"{TIENKUNG_URDF}: expected mesh URIs under {TIENKUNG_PACKAGE_PREFIX}")
    notes = []
    for name in sorted(set(re.findall(re.escape(TIENKUNG_PACKAGE_PREFIX) + r"meshes/([^\"']+)", text))):
        tri = _stl_triangles(dst / "meshes" / name)
        if len(tri) <= TIENKUNG_MAX_FACES:
            continue
        out_tri, cell = _cluster_mesh(tri, TIENKUNG_MAX_FACES)
        (dst / "meshes_emr").mkdir(exist_ok=True)
        _write_stl(dst / "meshes_emr" / name, out_tri, f"EMR vertex-clustered {name} cell {cell * 1e3:.3f} mm")
        text = text.replace(f"{TIENKUNG_PACKAGE_PREFIX}meshes/{name}", f"../meshes_emr/{name}")
        notes.append(f"{name}: {len(tri)} -> {len(out_tri)} triangles (cell {cell * 1e3:.3f} mm)")
    header = ("<!-- Derived by EMR scripts/setup/fetch_assets.py from tiangong3.urdf: mesh URIs "
              f"{TIENKUNG_PACKAGE_PREFIX}* -> ../*, meshes over {TIENKUNG_MAX_FACES} triangles -> "
              "../meshes_emr/* (vertex-clustered); otherwise unmodified. -->\n")
    out = text.replace(TIENKUNG_PACKAGE_PREFIX, "../")
    decl_end = out.find("?>") + 2 if out.lstrip().startswith("<?xml") else 0
    derived = out[:decl_end] + ("\n" if decl_end else "") + header + out[decl_end:].lstrip("\n")
    (dst / TIENKUNG_EMR_URDF).write_text(derived, encoding="utf-8")
    return notes


def _derive_tienkung(dst: Path) -> str:
    notes = derive_tienkung_urdf(dst)
    return (f"EMR uses {TIENKUNG_EMR_URDF}, derived from {TIENKUNG_URDF} (mesh URIs {TIENKUNG_PACKAGE_PREFIX}* -> "
            f"../*; meshes over {TIENKUNG_MAX_FACES} triangles vertex-clustered into meshes_emr/):\n"
            + "".join(f"  {n}\n" for n in notes))


# The LimX Oli URDF (HU_D04_01.urdf) names its meshes package://HU_D04_description/meshes/HU_D04_01/<name>.STL.
# The derived copy points them at ../meshes/HU_D04_01/ (relative to urdf/) so frax, MuJoCo and the fitting
# scripts resolve them without a ROS package path. Every mesh is under 70k triangles (MuJoCo reads 200k), so
# none is simplified; kinematics, inertias, limits and the foot collision boxes are unchanged.
LIMX_OLI_URDF = "urdf/HU_D04_01.urdf"
LIMX_OLI_EMR_URDF = "urdf/HU_D04_01_emr.urdf"
LIMX_OLI_PACKAGE_PREFIX = "package://HU_D04_description/"


def derive_limx_oli_urdf(dst: Path) -> int:
    """Write ``urdf/HU_D04_01_emr.urdf`` under ``dst``; returns the number of mesh URIs rewritten."""
    text = (dst / LIMX_OLI_URDF).read_text(encoding="utf-8")
    n = text.count(LIMX_OLI_PACKAGE_PREFIX)
    if n == 0:
        raise RuntimeError(f"{LIMX_OLI_URDF}: expected mesh URIs under {LIMX_OLI_PACKAGE_PREFIX}")
    header = ("<!-- Derived by EMR scripts/setup/fetch_assets.py from HU_D04_01.urdf: mesh URIs "
              f"{LIMX_OLI_PACKAGE_PREFIX}* -> ../*; otherwise unmodified. -->\n")
    out = text.replace(LIMX_OLI_PACKAGE_PREFIX, "../")
    decl_end = out.find("?>") + 2 if out.lstrip().startswith("<?xml") else 0
    derived = out[:decl_end] + ("\n" if decl_end else "") + header + out[decl_end:].lstrip("\n")
    (dst / LIMX_OLI_EMR_URDF).write_text(derived, encoding="utf-8")
    return n


def _derive_limx_oli(dst: Path) -> str:
    n = derive_limx_oli_urdf(dst)
    return (f"EMR uses {LIMX_OLI_EMR_URDF}, derived from {LIMX_OLI_URDF} ({n} mesh URIs {LIMX_OLI_PACKAGE_PREFIX}* "
            "-> ../*): 31 DoF (12 leg, 3 waist, 2 head, 14 arm; serial ankle and waist, the MJCF's parallel "
            "linkages are not used).\n")


# EngineAI's URDFs name their meshes package://resource/robot/<model>/meshes/<name>.dae (COLLADA, which MuJoCo
# cannot read) plus a few STL files, and give most links coarse collision primitives (spheres, cylinders and
# boxes that leave gaps along the thighs, shins and forearms; PM01's forearm and hand are one 3 cm cylinder and
# a 5 cm sphere). The derived copy, written by derive_engineai_urdf:
# * points each COLLADA mesh at the vendor's Wavefront copy next to it (../meshes/<name>.obj: same name, same
#   geometry in metres, z up) and every other mesh at ../meshes/<name> (relative to urdf/), so frax, MuJoCo and
#   the fitting scripts resolve them without a ROS package path;
# * replaces each link's collision geometry with its visual mesh (MuJoCo collides it as its convex hull, as the
#   Unitree, AgiBot and Tien Kung models' mesh collision geoms), so that the evaluation, the fitted collision
#   spheres and capsules and the floor points follow the robot's real shape;
# * drops the 2 cm marker spheres the vendor draws at the LINK_FOOT_L / LINK_FOOT_R frames (they would stick
#   out below the soles).
# Kinematics, inertias and limits are unchanged; the file is written with LF line endings (the T800 URDF
# upstream has CRLF) so that it is byte-identical on every platform.
ENGINEAI_URDF: dict[str, tuple[str, str, str, str]] = {  # group -> (vendor URDF, derived URDF, model folder, DoF note)
    "engineai_pm01": ("urdf/serial_pm01_edu.urdf", "urdf/serial_pm01_edu_emr.urdf", "pm01_edu",
                      "24 DoF: 12 leg, 1 waist, 10 arm, 1 head; serial ankles"),
    "engineai_t800": ("urdf/serial_t800.urdf", "urdf/serial_t800_emr.urdf", "t800",
                      "25 DoF: 12 leg, 1 waist, 10 arm, 2 head; serial ankles"),
}


def derive_engineai_urdf(dst: Path, group: str) -> dict[str, int]:
    """Write the derived URDF of an EngineAI group (see above); returns counts for SOURCE.txt."""
    import copy
    import xml.etree.ElementTree as ET

    src_rel, out_rel, model, _ = ENGINEAI_URDF[group]
    prefix = f"package://resource/robot/{model}/meshes/"
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring((dst / src_rel).read_text(encoding="utf-8"), parser=parser)
    counts = {"obj": 0, "collision_primitives": 0, "collision_meshes": 0, "markers": 0}
    for link in root.iter("link"):
        for col in link.findall("collision"):
            link.remove(col)
            counts["collision_primitives"] += 1
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:  # the foot-frame marker spheres
                link.remove(vis)
                counts["markers"] += 1
                continue
            uri = mesh.get("filename", "")
            if not uri.startswith(prefix):
                raise RuntimeError(f"{src_rel}: mesh URI {uri!r} is not under {prefix}")
            stem, ext = uri[len(prefix):].rsplit(".", 1)
            local = f"{stem}.obj" if ext.lower() == "dae" else f"{stem}.{ext}"
            if not (dst / "meshes" / local).is_file():
                raise RuntimeError(f"{src_rel}: {uri} has no meshes/{local}")
            mesh.set("filename", f"../meshes/{local}")
            counts["obj"] += local != f"{stem}.{ext}"
            col = ET.Element("collision")
            col.extend(copy.deepcopy(e) for e in vis if e.tag in ("origin", "geometry"))
            link.insert(list(link).index(vis) + 1, col)
            counts["collision_meshes"] += 1
    ET.indent(root, space="  ")
    header = (f"<!-- Derived by EMR scripts/setup/fetch_assets.py from {Path(src_rel).name}: mesh URIs {prefix}*.dae "
              "-> ../meshes/*.obj (the vendor's OBJ copies), other mesh URIs -> ../meshes/*; every link's collision "
              "geometry replaced by its visual mesh; the LINK_FOOT marker spheres dropped. Kinematics, inertias and "
              "limits unchanged. -->\n")
    text = '<?xml version="1.0" encoding="utf-8"?>\n' + header + ET.tostring(root, encoding="unicode") + "\n"
    (dst / out_rel).write_text(text, encoding="utf-8", newline="\n")
    return counts


def _derive_engineai(group: str) -> Callable[[Path], str]:
    def derive(dst: Path) -> str:
        src_rel, out_rel, _, dof = ENGINEAI_URDF[group]
        n = derive_engineai_urdf(dst, group)
        return (f"EMR uses {out_rel} ({dof}), derived from {src_rel}: {n['obj']} COLLADA mesh URIs pointed at the "
                f"vendor's same-named OBJ meshes, the other mesh URIs made relative; {n['collision_primitives']} "
                f"collision primitives replaced by the {n['collision_meshes']} visual meshes; {n['markers']} foot-frame "
                "marker spheres dropped; kinematics, inertias and limits unchanged.\n")
    return derive


@dataclass(frozen=True)
class Sparse:
    """A robot group fetched as one upstream folder plus the repository's licence file."""
    licence: str | None  # sparse-checkout pattern of the licence file at the repository root (None: it has none)
    licence_as: str = ""  # its name in the asset folder (default: the upstream name)
    symlinks: bool = False  # keep upstream symlinks (agibot_x2 ships meshes/meshes -> ., a self-link)
    derive: Callable[[Path], str] | None = None  # post-processing of the copy; returns extra SOURCE.txt lines
    parts: tuple[str, ...] = ()  # sub-folders of the upstream folder to check out (default: all of it)
    notices: tuple[str, ...] = ()  # other files at the repository root copied as they are (e.g. its README)


SPARSE: dict[str, Sparse] = {
    "agibot_a3": Sparse("/LICENSE.txt"),
    "booster_k1": Sparse("LICENSE"),
    "booster_t1": Sparse("LICENSE", derive=lambda _: (
        "EMR uses T1_29dof.urdf (29 DoF: 12 leg, 1 waist, 2 head, 14 arm; serial ankles).\n")),
    "agibot_x2": Sparse("/LICENSE", symlinks=True),
    "tienkung": Sparse("/licence", licence_as="LICENSE", derive=_derive_tienkung),
    "limx_oli": Sparse("/LICENSE", derive=_derive_limx_oli, parts=("urdf", "meshes", "xml")),
    "fourier_n1": Sparse("/LICENSE", derive=lambda _: (
        "EMR uses urdf/N1_raw.urdf (23 DoF: 12 leg, 1 waist yaw, 10 arm; the ankle rolls before it pitches).\n")),
    "engineai_pm01": Sparse(None, derive=_derive_engineai("engineai_pm01"), notices=("/README_EN.md",)),
    "engineai_t800": Sparse(None, derive=_derive_engineai("engineai_t800"), notices=("/README_EN.md",)),
}


def download_sparse(group: str, dst_root: Path, force: bool) -> None:
    g, s = GROUPS[group], SPARSE[group]
    ((rel, sub),) = g.items.items()
    dst = dst_root / rel
    if dst.exists() and not force:
        print(f"  keep {rel} (exists; --force replaces it)")
        return
    upstream = s.licence.lstrip("/") if s.licence else ""
    local = s.licence_as or upstream
    notices = [n.lstrip("/") for n in s.notices]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        folders = [f"{sub}/{part}" for part in s.parts] or [sub]
        run(["git", "sparse-checkout", "set", *folders, *([s.licence] if s.licence else []), *s.notices], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        remove_entry(dst)
        shutil.copytree(src / sub, dst, symlinks=s.symlinks)
        if upstream:
            shutil.copy2(src / upstream, dst / local)
        for name in notices:
            shutil.copy2(src / name, dst / Path(name).name)
    extra = s.derive(dst) if s.derive is not None else ""
    seen = f" (see {local}" + (f", the upstream file '{upstream}'" if local != upstream else "") + ")" if upstream else ""
    copied = "".join(f"Notice: {Path(n).name} (copied from the repository root as is)\n" for n in notices)
    folders = ", ".join(f"{sub}/{part}" for part in s.parts) or sub
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} ({folders})\nCommit: {g.commit}\nLicense: {g.license}{seen}\n"
        + copied + extra, encoding="utf-8")
    print(f"  fetched {rel}")


def download_unitree(dst_root: Path, force: bool) -> None:
    g = GROUPS["unitree_ros"]
    todo = {d: u for d, u in g.items.items() if force or not (dst_root / d).exists()}
    if not todo:
        print("  keep robots/unitree_* (exist; --force replaces them)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        run(["git", "sparse-checkout", "set", *todo.values()], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        for d, u in todo.items():
            dst = dst_root / d
            remove_entry(dst)
            shutil.copytree(src / u, dst)
            shutil.copy2(src / "LICENSE", dst / "LICENSE")
            (dst / "SOURCE.txt").write_text(
                f"Source: {g.repo.removeprefix('https://')} ({u})\nCommit: {g.commit}\nLicense: {g.license} "
                "(see LICENSE)\n", encoding="utf-8")
            print(f"  fetched {d}")


def download_wuji_hand2(dst_root: Path, force: bool) -> None:
    g = GROUPS["wuji_hand2"]
    dst = dst_root / "robots" / "wuji_hand2"
    if dst.exists() and not force:
        print("  keep robots/wuji_hand2 (exists; --force replaces it)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        sub = g.items["robots/wuji_hand2"]
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        run(["git", "sparse-checkout", "set", f"{sub}/urdf", f"{sub}/meshes", "LICENSE"], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        remove_entry(dst)
        body = src / sub
        (dst / "urdf").mkdir(parents=True)
        for side in ("right", "left"):
            urdf = body / "urdf" / f"{side}.urdf"
            shutil.copy2(urdf, dst / "urdf" / urdf.name)
            (dst / "meshes" / side).mkdir(parents=True, exist_ok=True)
            for mesh in sorted(set(re.findall(r'\.\./(meshes/[^"]*)', urdf.read_text(encoding="utf-8")))):
                shutil.copy2(body / mesh, dst / mesh)
        shutil.copy2(src / "LICENSE", dst / "LICENSE")
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} ({sub})\n"
        f"Commit: {g.commit}\nLicense: {g.license} (see LICENSE)\n"
        "Only urdf/{right,left}.urdf and the meshes they reference are kept.\n", encoding="utf-8")
    print("  fetched robots/wuji_hand2")


def download_rp1(dst_root: Path, force: bool) -> None:
    g = GROUPS["roboparty_rp1"]
    dst = dst_root / "robots" / "roboparty_rp1"
    if dst.exists() and not force:
        print("  keep robots/roboparty_rp1 (exists; --force replaces it)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", g.repo, str(src)])
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        remove_entry(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')}\n"
        f"Commit: {g.commit}\n"
        f"License: {g.license}\n"
        "EMR uses urdf/rp1.urdf (28 DoF body: 12 leg, 2 waist, 14 arm) and aligns HOI hand mounts against "
        "urdf/rp1_hand.urdf.\n", encoding="utf-8")
    print("  fetched robots/roboparty_rp1")


def _extract_7z(archive: Path, out_dir: Path) -> None:
    for tool, cmd in (("7z", ["7z", "x", "-y", f"-o{out_dir}", str(archive)]),
                      ("7za", ["7za", "x", "-y", f"-o{out_dir}", str(archive)]),
                      ("7zr", ["7zr", "x", "-y", f"-o{out_dir}", str(archive)]),
                      ("bsdtar", ["bsdtar", "-xf", str(archive), "-C", str(out_dir)])):
        if shutil.which(tool):
            run(cmd)
            return
    try:
        import py7zr  # type: ignore[import-not-found]

        py7zr.SevenZipFile(archive).extractall(out_dir)
        return
    except ImportError:
        pass
    if shutil.which("uv"):
        run(["uv", "run", "--no-project", "--with", "py7zr", "python", "-c",
             "import py7zr, sys; py7zr.SevenZipFile(sys.argv[1]).extractall(sys.argv[2])",
             str(archive), str(out_dir)])
        return
    raise RuntimeError("cannot extract .7z archive: install 7z, bsdtar, py7zr or uv")


def download_rp_hand(dst_root: Path, force: bool) -> None:
    import urllib.request

    g = GROUPS["rp_hand"]
    dst = dst_root / "robots" / "rp_hand"
    if dst.exists() and not force:
        print("  keep robots/rp_hand (exists; --force replaces it)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        run(["git", "sparse-checkout", "set", "LICENSES.md", "NOTICE.md", "resources"], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        archive = tmp_path / "DH116S_URDF_MJCF_Files_2026_4_9.7z"
        urllib.request.urlretrieve(RP_HAND_ARCHIVE_URL, archive)
        got = sha256(archive)
        if got != RP_HAND_ARCHIVE_SHA256:
            raise RuntimeError(f"DH116S archive SHA-256 mismatch: expected {RP_HAND_ARCHIVE_SHA256}, got {got}")
        ext = tmp_path / "ext"
        ext.mkdir()
        _extract_7z(archive, ext)
        inner = ext / "DH116S_URDF_MJCF_Files_2026_4_9"
        remove_entry(dst)
        dst.mkdir(parents=True)
        for pkg in ("DH116S-R000-A1", "DH116S-L000-A1"):
            shutil.copytree(inner / pkg, dst / pkg)
        for meta_file in ("LICENSES.md", "NOTICE.md",
                          "resources/model-inspection-2026.10.19.json",
                          "resources/resources-2026.10.05/manifest.json",
                          "resources/resources-2026.10.05/SHA256SUMS.txt"):
            shutil.copy2(src / meta_file, dst / Path(meta_file).name)
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')}\n"
        f"Commit: {g.commit}\n"
        f"Archive: {RP_HAND_ARCHIVE_URL.removeprefix('https://')}\n"
        f"Archive-SHA256: {RP_HAND_ARCHIVE_SHA256}\n"
        f"License: {g.license} (LICENSES.md: no repository licence selected; DH116S-*/package.xml declares BSD; "
        "see LICENSES.md, NOTICE.md)\n"
        "Derive robots/rp_hand_emr with scripts/setup/derive_rp_hand.py.\n", encoding="utf-8")
    print("  fetched robots/rp_hand")


def download_linker_hand(group: str, dst_root: Path, force: bool) -> None:
    """One Linker Hand model folder (``right/``, ``left/``: URDF and meshes) plus the repository LICENSE."""
    g = GROUPS[group]
    ((rel, sub),) = g.items.items()
    dst = dst_root / rel
    if dst.exists() and not force:
        print(f"  keep {rel} (exists; --force replaces it)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        run(["git", "sparse-checkout", "set", sub, "/LICENSE"], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        remove_entry(dst)
        shutil.copytree(src / sub, dst)
        shutil.copy2(src / "LICENSE", dst / "LICENSE")
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} ({sub})\nCommit: {g.commit}\nLicense: {g.license} (see LICENSE)\n"
        f"Derive robots/{Path(rel).name}_emr with scripts/setup/derive_linker_hand.py.\n", encoding="utf-8")
    print(f"  fetched {rel}")


def check(dst_root: Path, groups: list[str] | None = None) -> bool:
    """Verify the pinned SHA-256 (:data:`CHECKSUMS`) of every vendor model file of ``groups`` (default: all).

    Prints one line per file (``ok``, ``CHECKSUM MISMATCH`` or ``missing``) and one per group without a pin
    (``NO CHECKSUM PINNED``), then a summary; True only when every requested group has pins and all of them match.
    """
    targets = list(GROUPS if groups is None else dict.fromkeys(groups))
    print("[check] SHA-256 of the pinned vendor model files")
    counts = {"ok": 0, "failed": 0}
    for group in targets:
        pins = CHECKSUMS.get(group)
        if not pins:
            print(f"  {group}: NO CHECKSUM PINNED")
            counts["failed"] += 1
            continue
        for rel, expected in pins.items():
            path = dst_root / rel
            if not path.is_file():
                verdict = "missing"
            else:
                verdict = "ok" if sha256(path) == expected else "CHECKSUM MISMATCH"
            print(f"  {rel}: {verdict}")
            counts["ok" if verdict == "ok" else "failed"] += 1
    all_ok = counts["failed"] == 0 and counts["ok"] > 0
    print(f"[check] {'passed' if all_ok else 'FAILED'}: {counts['ok']} ok, {counts['failed']} failed "
          f"({len(targets)} group{'s' if len(targets) != 1 else ''})")
    return all_ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    p.add_argument("--link-from", type=Path, action="append", default=[],
                   help="local assets root or upstream checkout to link instead of downloading (repeatable; "
                        "relative paths resolve against the current directory)")
    p.add_argument("--no-download", action="store_true", help="only link; skip groups without a local copy")
    p.add_argument("--force", action="store_true", help="replace existing entries")
    p.add_argument("--check", action="store_true",
                   help="verify the pinned SHA-256 of every vendor model file of the --groups afterwards; exit 1 "
                        "when a file is missing or differs (or a group has no pin)")
    args = p.parse_args(argv)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sources = [s.absolute() for s in args.link_from]  # keep symlinked roots as given
    for group in args.groups:
        print(f"[{group}]")
        local = find_local(group, sources)
        if local is not None:
            for dst, src in local.items():
                link_asset(src, ASSETS_DIR / dst, args.force)
        elif args.no_download:
            present = all((ASSETS_DIR / dst).exists() for dst in GROUPS[group].items)
            print("  present (kept; --no-download)" if present else "  no local copy found; skipped (--no-download)")
        elif group == "sharpa_wave":
            download_sharpa(ASSETS_DIR, args.force)
        elif group == "wuji_hand2":
            download_wuji_hand2(ASSETS_DIR, args.force)
        elif group == "roboparty_rp1":
            download_rp1(ASSETS_DIR, args.force)
        elif group == "rp_hand":
            download_rp_hand(ASSETS_DIR, args.force)
        elif group in LINKER_HAND_URDF_SHA256:
            download_linker_hand(group, ASSETS_DIR, args.force)
        elif group in SPARSE:
            download_sparse(group, ASSETS_DIR, args.force)
        else:
            download_unitree(ASSETS_DIR, args.force)
    if args.check:
        return 0 if check(ASSETS_DIR, args.groups) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
