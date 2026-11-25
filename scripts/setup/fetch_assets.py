"""Fetch the robot assets EMR uses into the assets root (``EMR_ASSETS_DIR``, default ``assets/``).

Assets are not tracked by git. Every asset group is pinned to an upstream commit (see docs/ASSETS.md):

* ``sharpa_wave``: SHARPA Wave right and left hands from sharpa-robotics/sharpa-urdf-usd-xml
  (``wave_01/right_sharpa_wave``, ``wave_01/left_sharpa_wave``; each URDF and the meshes it
  references) -> ``robots/sharpa_wave`` (right) and ``robots/sharpa_wave/left``.
* ``unitree_ros``: Unitree G1, H2 and the Dex5-1 right hand from unitreerobotics/unitree_ros
  (sparse checkout of ``robots/g1_description``, ``robots/h2_description`` and
  ``robots/dexterous_hand_description/dex5_1``) -> ``robots/unitree_g1``,
  ``robots/unitree_h2``, ``robots/unitree_dex5``.

Instead of downloading, ``--link-from DIR`` reuses a local copy through relative symlinks:
``DIR`` is either an assets root laid out like ours (``DIR/robots/sharpa_wave``, e.g. another
checkout's ``assets/``) or a unitree_ros checkout (``DIR/robots/g1_description``). Several
``--link-from`` may be given; a group found in one of them is linked, the others are downloaded
(unless ``--no-download``). Existing entries are left alone unless ``--force``.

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
from dataclasses import dataclass
from pathlib import Path

from extreme_motion_retargeting.paths import ASSETS_DIR


@dataclass(frozen=True)
class Group:
    repo: str
    commit: str
    license: str
    # destination (relative to the assets root) -> source path inside the upstream repository
    items: dict[str, str]


GROUPS: dict[str, Group] = {
    "sharpa_wave": Group(
        "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml", "0d19cac602f46456b819e4b6a2c09a74982c9a3e",
        "Apache-2.0", {"robots/sharpa_wave": "wave_01/right_sharpa_wave"}),
    "unitree_ros": Group(
        "https://github.com/unitreerobotics/unitree_ros", "38a9b00ecbff0b70e85a7627eb9c65db9a2341f7",
        "BSD-3-Clause",
        {"robots/unitree_g1": "robots/g1_description", "robots/unitree_h2": "robots/h2_description",
         "robots/unitree_dex5": "robots/dexterous_hand_description/dex5_1"}),
}

# SHA-256 of the SHARPA Wave files the published results were produced with (docs/ASSETS.md).
SHARPA_URDF_SHA256 = "7a9ab7f824482d23765b2da40b7e96fc605e7e70eda4615a5ca51fea88afb845"


def run(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_link(target: Path, link: Path, force: bool) -> None:
    """``link -> target`` as a relative symlink."""
    if link.is_symlink() or link.exists():
        if not force:
            print(f"  keep {link.relative_to(ASSETS_DIR.parent) if link.is_relative_to(ASSETS_DIR.parent) else link.name}"
                  " (exists; --force replaces it)")
            return
        if link.is_symlink() or link.is_file():
            link.unlink()
        else:
            shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(os.path.abspath(target), link.parent.resolve()), target_is_directory=target.is_dir())
    print(f"  link {link.relative_to(ASSETS_DIR)} -> {os.path.relpath(os.path.abspath(target), link.parent.resolve())}")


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
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        # The right hand at the top (as before), the left hand in left/ (same mesh file names).
        for side, out in (("right", dst), ("left", dst / "left")):
            hand = src / "wave_01" / f"{side}_sharpa_wave"
            urdf = hand / f"{side}_sharpa_wave.urdf"
            (out / "meshes").mkdir(parents=True)
            shutil.copy2(urdf, out / urdf.name)
            for mesh in sorted(set(re.findall(r'meshes/[^"]*', urdf.read_text()))):
                shutil.copy2(hand / mesh, out / mesh)
        for name in ("LICENSE.txt", "NOTICE.txt"):
            shutil.copy2(src / name, dst / name)
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} (wave_01/right_sharpa_wave, wave_01/left_sharpa_wave)\n"
        f"Commit: {g.commit}\nLicense: {g.license} (see LICENSE.txt, NOTICE.txt)\n"
        "Only the meshes referenced by right_sharpa_wave.urdf and left_sharpa_wave.urdf are kept.\n")
    print("  fetched robots/sharpa_wave")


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
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            elif dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src / u, dst)
            shutil.copy2(src / "LICENSE", dst / "LICENSE")
            (dst / "SOURCE.txt").write_text(
                f"Source: {g.repo.removeprefix('https://')} ({u})\nCommit: {g.commit}\nLicense: {g.license} "
                "(see LICENSE)\n")
            print(f"  fetched {d}")


def check(dst_root: Path) -> bool:
    urdf = dst_root / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf"
    if not urdf.is_file():
        print("  missing robots/sharpa_wave/right_sharpa_wave.urdf")
        return False
    ok = sha256(urdf) == SHARPA_URDF_SHA256
    print(f"  robots/sharpa_wave/right_sharpa_wave.urdf: {'ok' if ok else 'CHECKSUM MISMATCH'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    p.add_argument("--link-from", type=Path, action="append", default=[],
                   help="local assets root or upstream checkout to link instead of downloading (repeatable; "
                        "relative paths resolve against the current directory)")
    p.add_argument("--no-download", action="store_true", help="only link; skip groups without a local copy")
    p.add_argument("--force", action="store_true", help="replace existing entries")
    p.add_argument("--check", action="store_true", help="verify the SHARPA Wave URDF checksum afterwards")
    args = p.parse_args(argv)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sources = [s.absolute() for s in args.link_from]  # keep symlinked roots as given
    for group in args.groups:
        print(f"[{group}]")
        local = find_local(group, sources)
        if local is not None:
            for dst, src in local.items():
                relative_link(src, ASSETS_DIR / dst, args.force)
        elif args.no_download:
            print("  no local copy found; skipped (--no-download)")
        elif group == "sharpa_wave":
            download_sharpa(ASSETS_DIR, args.force)
        else:
            download_unitree(ASSETS_DIR, args.force)
    if args.check and "sharpa_wave" in args.groups:
        return 0 if check(ASSETS_DIR) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
