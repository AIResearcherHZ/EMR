"""Download the RoboParty parkour mocap clips (``YaojieShen/hhtools_parkour_mocap``, Apache-2.0) into EMR's data root.

The Hugging Face dataset holds 143 clips at 120 Hz in the PARC MS layout of human-humanoid-tools (hhtools)::

    <clip>/<clip>.pkl              PARC MSFileData: motion_data + terrain_data + misc_data (pickled blobs)
    <clip>/<clip>_terrain.obj      static obstacle mesh (absent for the 5 flat-ground flips)
    manifest.json                  per-clip conversion record (terrain, bake frame, obstacles, warnings)

The files go to ``<data root>/raw_datasets/parkour/hhtools_parkour_mocap/`` (data root: ``$EMR_DATA_DIR``, default
``data/``) or ``--out``. Only the Python standard library is used (no ``huggingface_hub``): the file list comes from
the Hub's tree API at a pinned revision, every LFS file is checked against its SHA-256, and files already present
with the right hash are skipped, so a rerun resumes an interrupted download.

Examples::

    uv run python scripts/data/parkour/download_parkour_mocap.py                      # all 143 clips (~250 MB)
    uv run python scripts/data/parkour/download_parkour_mocap.py --tasks PKO001 PKO013 --limit 2   # a subset
    uv run python scripts/data/parkour/download_parkour_mocap.py --list               # print the clips only
    uv run python scripts/data/parkour/download_parkour_mocap.py --link-from <existing copy>       # link, no download

``--link-from`` makes the destination a symbolic link to a copy that already exists elsewhere (e.g. a shared
drive); the link is relative when both paths share a root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_ID = "YaojieShen/hhtools_parkour_mocap"
# the revision EMR's parkour loader and tests were checked against (2026-11-12); --revision main takes the latest
REVISION = "a5424078e9d39d41e683d3d2549ae89adea056b8"
HUB = "https://huggingface.co"
TASK_RE = re.compile(r"^D\d{4}_(?P<task>[A-Za-z]+\d*)_")


def data_root() -> Path:
    v = os.environ.get("EMR_DATA_DIR")
    p = Path(v).expanduser() if v else Path("data")
    return p if p.is_absolute() else REPO_ROOT / p


def default_out() -> Path:
    return data_root() / "raw_datasets" / "parkour" / "hhtools_parkour_mocap"


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "emr-data-download/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_files(repo: str, revision: str) -> list[dict]:
    """``[{path, size, sha256 | None}]`` of every file of the dataset at ``revision``."""
    url = f"{HUB}/api/datasets/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    out = []
    for e in json.loads(_get(url)):
        if e.get("type") == "file":
            out.append({"path": e["path"], "size": int(e["size"]), "sha256": (e.get("lfs") or {}).get("oid")})
    return out


def clip_of(path: str) -> str | None:
    return path.split("/", 1)[0] if "/" in path else None


def task_of(clip: str) -> str:
    """``PKO001`` of ``D0429_PKO001_...``; the five flat-ground flips have no task code (``flat``)."""
    m = TASK_RE.match(clip)
    return m.group("task") if m and m.group("task").startswith("PKO") else "flat"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_done(dst: Path, entry: dict) -> bool:
    if not dst.is_file() or dst.stat().st_size != entry["size"]:
        return False
    return entry["sha256"] is None or sha256_of(dst) == entry["sha256"]


def fetch(repo: str, revision: str, entry: dict, dst: Path, retries: int = 3) -> None:
    url = f"{HUB}/datasets/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(entry['path'])}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            tmp.write_bytes(_get(url, timeout=300.0))
            if tmp.stat().st_size != entry["size"]:
                raise OSError(f"size {tmp.stat().st_size} != {entry['size']}")
            if entry["sha256"] is not None and sha256_of(tmp) != entry["sha256"]:
                raise OSError("SHA-256 mismatch")
            tmp.replace(dst)
            return
        except OSError as exc:
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise OSError(f"{entry['path']}: {exc}") from exc
            time.sleep(2.0 * attempt)


def link_existing(src: Path, out: Path) -> None:
    if not (src / "manifest.json").is_file() and not any(src.glob("*/*.pkl")):
        raise SystemExit(f"--link-from {src.name}: no PARC MS clips there")
    if out.exists() or out.is_symlink():
        raise SystemExit(f"{out.name} exists; remove it first to replace it with a link")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        target = os.path.relpath(src.resolve(), out.parent.resolve())
    except ValueError:  # another drive (Windows): an absolute link target, built at run time, not stored
        target = str(src.resolve())
    out.symlink_to(target, target_is_directory=True)
    print(f"linked {out.name} -> {target}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="destination (default <data>/raw_datasets/parkour/...)")
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--revision", default=REVISION, help="Hub revision (default: the pinned one)")
    ap.add_argument("--tasks", nargs="*", default=None, help="task codes to keep, e.g. PKO001 PKO013 flat")
    ap.add_argument("--clips", nargs="*", default=None, help="clip folder names (or substrings) to keep")
    ap.add_argument("--limit", type=int, default=None, help="at most this many clips per task")
    ap.add_argument("--list", action="store_true", help="print the selected clips and exit")
    ap.add_argument("--link-from", type=Path, default=None, help="link an existing copy instead of downloading")
    args = ap.parse_args(argv)

    out = (args.out if args.out is not None else default_out()).expanduser()
    out = out if out.is_absolute() else Path.cwd() / out
    if args.link_from is not None:
        link_existing(args.link_from.expanduser(), out)
        return 0

    files = list_files(args.repo, args.revision)
    clips = sorted({c for f in files if (c := clip_of(f["path"])) is not None})
    keep: list[str] = []
    per_task: dict[str, int] = {}
    for c in clips:
        t = task_of(c)
        if args.tasks and t not in args.tasks:
            continue
        if args.clips and not any(s in c for s in args.clips):
            continue
        if args.limit is not None and per_task.get(t, 0) >= args.limit:
            continue
        per_task[t] = per_task.get(t, 0) + 1
        keep.append(c)
    if args.list:
        for c in keep:
            print(f"{task_of(c):7s} {c}")
        print(f"{len(keep)} of {len(clips)} clips; per task: {dict(sorted(per_task.items()))}")
        return 0

    sel = set(keep)
    todo = [f for f in files if (clip_of(f["path"]) in sel) or (clip_of(f["path"]) is None)]
    total = sum(f["size"] for f in todo)
    print(f"{args.repo}@{args.revision[:12]}: {len(keep)} clips, {len(todo)} files, {total / 1e6:.1f} MB -> {out.name}")
    done_bytes = 0
    skipped = 0
    t0 = time.perf_counter()
    for i, f in enumerate(todo, 1):
        dst = out / f["path"]
        if is_done(dst, f):
            skipped += 1
        else:
            fetch(args.repo, args.revision, f, dst)
        done_bytes += f["size"]
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} files, {done_bytes / 1e6:.1f} MB ({skipped} already present)", flush=True)
    (out / "EMR_DOWNLOAD.json").write_text(
        json.dumps(
            {"repo": args.repo, "revision": args.revision, "clips": len(keep), "files": len(todo), "bytes": total},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"done in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
