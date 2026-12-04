"""Fetch the robot assets EMR uses into the assets root (``EMR_ASSETS_DIR``, default ``assets/``).

Assets are not tracked by git. Every asset group is pinned to an upstream commit (see docs/ASSETS.md):

* ``sharpa_wave``: SHARPA Wave right and left hands from sharpa-robotics/sharpa-urdf-usd-xml
  (``wave_01/right_sharpa_wave``, ``wave_01/left_sharpa_wave``; each URDF and the meshes it
  references) -> ``robots/sharpa_wave`` (right) and ``robots/sharpa_wave/left``.
* ``unitree_ros``: Unitree G1, H2 and the Dex5-1 right hand from unitreerobotics/unitree_ros
  (sparse checkout of ``robots/g1_description``, ``robots/h2_description`` and
  ``robots/dexterous_hand_description/dex5_1``) -> ``robots/unitree_g1``,
  ``robots/unitree_h2``, ``robots/unitree_dex5``.
* ``agibot_a3``: AgiBot Expedition A3 (P1.0, 31 DoF) from AgibotTech/A3-A3U-robot-model
  (sparse checkout of ``a3_p1d0`` and ``LICENSE.txt``) -> ``robots/agibot_a3``.
* ``booster_k1``: Booster Robotics K1 (22 DoF) from BoosterRobotics/booster_assets
  (sparse checkout of ``robots/K1``) -> ``robots/booster_k1``.
* ``agibot_x2``: AgiBot Lingxi X2 Ultra (new version, 31 DoF) from AgibotTech/agibot_x2_urdf
  (sparse checkout of ``X2_URDF-v1.4.0`` and ``LICENSE``) -> ``robots/agibot_x2``.
* ``tienkung``: X-Humanoid Tien Kung 3.0 (``tiangong3`` V3, 31 DoF) from Open-X-Humanoid/TienKung_URDF
  (sparse checkout of ``tiangong3_urdf`` and ``licence``) -> ``robots/tienkung``, plus
  ``urdf/tiangong3_emr.urdf``: the vendor URDF with its ``package://`` mesh URIs made relative and
  the meshes MuJoCo cannot load (over 200k triangles) or that are slow to render vertex-clustered
  into ``meshes_emr/``.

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
from collections.abc import Callable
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
    "agibot_a3": Group(
        "https://github.com/AgibotTech/A3-A3U-robot-model", "4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77",
        "MulanPSL-2.0", {"robots/agibot_a3": "a3_p1d0"}),
    "booster_k1": Group(
        "https://github.com/BoosterRobotics/booster_assets", "12a97516f57469078707afb587a5f84c1cb110d1",
        "BSD-3-Clause", {"robots/booster_k1": "robots/K1"}),
    "agibot_x2": Group(
        "https://github.com/AgibotTech/agibot_x2_urdf", "575cc6b988f976c23550e0db85aa1e5475d3652d",
        "MulanPSL-2.0", {"robots/agibot_x2": "X2_URDF-v1.4.0"}),
    "tienkung": Group(
        "https://github.com/Open-X-Humanoid/TienKung_URDF", "d9f04ec2b950ba1c4858923f2f5621e4727a5ac2",
        "OpenAtom Open Hardware License 1.0", {"robots/tienkung": "tiangong3_urdf"}),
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
    text = (dst / TIENKUNG_URDF).read_text()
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
    (dst / TIENKUNG_EMR_URDF).write_text(out[:decl_end] + ("\n" if decl_end else "") + header + out[decl_end:].lstrip("\n"))
    return notes


def _derive_tienkung(dst: Path) -> str:
    notes = derive_tienkung_urdf(dst)
    return (f"EMR uses {TIENKUNG_EMR_URDF}, derived from {TIENKUNG_URDF} (mesh URIs {TIENKUNG_PACKAGE_PREFIX}* -> "
            f"../*; meshes over {TIENKUNG_MAX_FACES} triangles vertex-clustered into meshes_emr/):\n"
            + "".join(f"  {n}\n" for n in notes))


@dataclass(frozen=True)
class Sparse:
    """A robot group fetched as one upstream folder plus the repository's licence file."""
    licence: str  # sparse-checkout pattern of the licence file at the repository root
    licence_as: str = ""  # its name in the asset folder (default: the upstream name)
    symlinks: bool = False  # keep upstream symlinks (agibot_x2 ships meshes/meshes -> ., a self-link)
    derive: Callable[[Path], str] | None = None  # post-processing of the copy; returns extra SOURCE.txt lines


SPARSE: dict[str, Sparse] = {
    "agibot_a3": Sparse("/LICENSE.txt"),
    "booster_k1": Sparse("LICENSE"),
    "agibot_x2": Sparse("/LICENSE", symlinks=True),
    "tienkung": Sparse("/licence", licence_as="LICENSE", derive=_derive_tienkung),
}


def download_sparse(group: str, dst_root: Path, force: bool) -> None:
    g, s = GROUPS[group], SPARSE[group]
    ((rel, sub),) = g.items.items()
    dst = dst_root / rel
    if dst.exists() and not force:
        print(f"  keep {rel} (exists; --force replaces it)")
        return
    upstream = s.licence.lstrip("/")
    local = s.licence_as or upstream
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse", g.repo, str(src)])
        run(["git", "sparse-checkout", "set", sub, s.licence], cwd=src)
        run(["git", "checkout", "--quiet", g.commit], cwd=src)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src / sub, dst, symlinks=s.symlinks)
        shutil.copy2(src / upstream, dst / local)
    extra = s.derive(dst) if s.derive is not None else ""
    seen = f"see {local}" + (f", the upstream file '{upstream}'" if local != upstream else "")
    (dst / "SOURCE.txt").write_text(
        f"Source: {g.repo.removeprefix('https://')} ({sub})\nCommit: {g.commit}\nLicense: {g.license} ({seen})\n"
        + extra)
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
        elif group in SPARSE:
            download_sparse(group, ASSETS_DIR, args.force)
        else:
            download_unitree(ASSETS_DIR, args.force)
    if args.check and "sharpa_wave" in args.groups:
        return 0 if check(ASSETS_DIR) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
