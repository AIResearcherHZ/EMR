"""Download and SHA-256 verify Archon Robotics Anchor 1 policy & MuJoCo assets into ``assets/policies/anchor1/``.

Downloads the two official public release archives from ``ArchonRobotics/anchor`` on Hugging Face
(``anchor_1_release_v0_policy.tar.gz`` and ``anchor_assets.tar.gz``, licensed under CC-BY-NC-4.0 by
Archon Robotics) into EMR's gitignored ``assets/policies/anchor1/`` directory so
``scripts/teleop/anchor1_sim.py`` can run pure-Python CPU MuJoCo Sim-Deploy out of the box.

Usage::

    uv run python scripts/setup/fetch_anchor1.py
    uv run python scripts/setup/fetch_anchor1.py --check
    uv run python scripts/setup/fetch_anchor1.py --dest /custom/path
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from emr.tasks.teleop.anchor1.sim import (
    default_anchor1_assets_dir,
    resolve_anchor1_policy_dir,
    resolve_anchor1_sim_dir,
)

HF_BASE_URL = "https://huggingface.co/ArchonRobotics/anchor/resolve/main"

ARCHIVES: tuple[dict[str, str], ...] = (
    {
        "name": "anchor_1_release_v0_policy.tar.gz",
        "url": f"{HF_BASE_URL}/anchor_1_release_v0_policy.tar.gz",
        "sha256": "c748503517cc7835870d6bcd411ddd3ba2cf09ebf7b3d9dee41a12242376498a",
        "subdir": "policy",
    },
    {
        "name": "anchor_assets.tar.gz",
        "url": f"{HF_BASE_URL}/anchor_assets.tar.gz",
        "sha256": "89b492db05500bc1a0620734c137f986255aee8e6459a52adbc214139250b65b",
        "subdir": "assets",
    },
)

POLICY_FILE_SHA256: dict[str, str] = {
    "encoder.onnx": "3b105f401e1674d60ebfde2a2cdcb3fad35f85afe3cfe3d69e1fb3ba87915852",
    "decoder.onnx": "d3ef05af1cbb99e804fe14ef94cc8e8bc74809a5f83489eae41b7933fd079fec",
    "g1_29dof_validated_v1.xml": "13b94775f97639f1e3056b70b44bb934077e7dec0c58164a8871cd8dee5a23c1",
    "feedback_contract.json": "3c3b525a829f3ba3d399f2a3e140f30e8525aab9ba60c2f7ff9367ee53002157",
    "observation_config.yaml": "4c6ea220cd12f7875149d324f2074a569aa738e77ce73c78ea4640bce678b229",
    "numeric_fixture.npz": "95412d8f9507a456a549e7f499eb9406de82c828ab9a3b09874593da678ec114",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_installed(dest: Path) -> tuple[bool, list[str]]:
    """Verify that Anchor 1 policy files (with SHA-256) and MuJoCo scene assets exist under ``dest``."""
    errors: list[str] = []
    try:
        pdir = resolve_anchor1_policy_dir(dest)
    except FileNotFoundError as exc:
        errors.append(str(exc))
        pdir = None

    if pdir is not None:
        for fname, expected in POLICY_FILE_SHA256.items():
            fpath = pdir / fname
            if not fpath.is_file():
                errors.append(f"Missing policy file: {fpath}")
            else:
                actual = sha256_file(fpath)
                if actual != expected:
                    errors.append(f"SHA-256 mismatch for {fname}: got {actual[:12]}..., expected {expected[:12]}...")

    try:
        sdir = resolve_anchor1_sim_dir(dest)
        for req in ("brainco_matched.xml", "scene.xml"):
            if not (sdir / req).is_file():
                errors.append(f"Missing MuJoCo asset: {sdir / req}")
    except FileNotFoundError as exc:
        errors.append(str(exc))

    return not errors, errors


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            dest_member = (resolved_target / member.name).resolve()
            if not dest_member.is_relative_to(resolved_target):
                raise RuntimeError(f"Refusing unsafe tar member outside target dir: {member.name!r}")
        tf.extractall(resolved_target, filter="data")


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "emr-fetch-anchor1/0.2"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = 100.0 * done / total
                print(
                    f"\r  downloading {dst.name}: {done / 1e6:5.1f} / {total / 1e6:5.1f} MB ({pct:5.1f}%)",
                    end="",
                    flush=True,
                )
    if total > 0:
        print()
    os.replace(tmp, dst)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download and verify Archon Robotics Anchor 1 assets for MuJoCo Sim-Deploy."
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=default_anchor1_assets_dir(),
        help="Destination directory (default: assets/policies/anchor1).",
    )
    ap.add_argument("--check", action="store_true", help="Verify installed Anchor 1 assets without downloading.")
    ap.add_argument("--force", action="store_true", help="Re-download and re-extract even if already verified.")
    ap.add_argument(
        "--local-tarballs",
        type=Path,
        default=None,
        help="Optional directory containing pre-downloaded policy/assets tarballs (offline install).",
    )
    ap.add_argument("--keep-tarballs", action="store_true", help="Keep downloaded .tar.gz archives after extraction.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dest: Path = args.dest

    if args.check:
        ok, errors = verify_installed(dest)
        if ok:
            print(f"[OK] Anchor 1 assets verified under {dest}")
            print(f"     policy_dir = {resolve_anchor1_policy_dir(dest)}")
            print(f"     sim_dir    = {resolve_anchor1_sim_dir(dest)}")
            return 0
        print(f"[MISSING/INVALID] Anchor 1 assets under {dest}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if not args.force:
        ok, _ = verify_installed(dest)
        if ok:
            print(f"[OK] Anchor 1 assets already installed and verified under {dest} (pass --force to re-fetch).")
            return 0

    print("Fetching Archon Robotics Anchor 1 open release (CC-BY-NC-4.0, ArchonRobotics/anchor)...")
    dest.mkdir(parents=True, exist_ok=True)
    cache_dir = dest / "_downloads"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        for spec in ARCHIVES:
            tar_path = cache_dir / spec["name"]
            if args.local_tarballs is not None:
                local_candidates = (
                    args.local_tarballs / spec["name"],
                    args.local_tarballs / ("policy.tar.gz" if spec["subdir"] == "policy" else "assets.tar.gz"),
                )
                found = next((p for p in local_candidates if p.is_file()), None)
                if found is None:
                    raise FileNotFoundError(f"Tarball {spec['name']} not found in {args.local_tarballs}")
                shutil.copy2(found, tar_path)
            else:
                _download_file(spec["url"], tar_path)

            digest = sha256_file(tar_path)
            if digest != spec["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {spec['name']}: got {digest}, expected {spec['sha256']}"
                )
            print(f"  verified SHA-256 ({spec['name']}): {digest[:16]}...")
            _safe_extract_tar(tar_path, dest / spec["subdir"])
            if not args.keep_tarballs:
                tar_path.unlink(missing_ok=True)
    finally:
        if not args.keep_tarballs and cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)

    ok, errors = verify_installed(dest)
    if not ok:
        print("[ERROR] Post-install verification failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[OK] Anchor 1 assets installed and verified under {dest}")
    print(f"     policy_dir = {resolve_anchor1_policy_dir(dest)}")
    print(f"     sim_dir    = {resolve_anchor1_sim_dir(dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
