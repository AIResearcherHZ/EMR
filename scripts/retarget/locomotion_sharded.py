"""Resumable, sharded, memory-bounded EMR locomotion retargeting driver.

Supports two scalable layouts on single-threaded CPU shards (pin each shard with ``taskset -c <core>``):

* ``--mode clips``: reads per-clip SMPL-X or SOMA ``.npz`` files from ``--in-dir``, sorts by padded
  frame length (``--bucket``), round-robins across ``--shard i/n``, drops compiled JAX programs between
  padded buckets so RSS stays flat, and writes per-clip ``.npz`` outputs to ``--out-dir``.
* ``--mode packed``: reads an explicit clip list (``--clips-json`` + ``--dataset-key``) from a large
  SOMA/SMPL-X directory (e.g. ``bones_seed_flat``'s 114,014 moves), prefetches the next chunk in the
  background, writes atomic chunk ``u*.npz`` files per shard, and merges them into sorted
  ``part_000..NNN.npz`` + ``index.json`` with ``--pack-only``.

Self-collision avoidance is enabled by default (``--no-self-collision`` turns it off).

Examples::

    # Re-retarget OMOMO on shard 0/4 with the Unitree G1 OMOMO preset (pelvis.rot_weight=40)
    taskset -c 4 uv run python scripts/retarget/locomotion_sharded.py \\
        --mode clips --robot unitree_g1 --human-model smplx \\
        --config src/emr/configs/locomotion/smplx_to_unitree_g1_omomo.json \\
        --in-dir /path/to/inputs_smplx/omomo --out-dir /path/to/omomo --shard 0/4

    # Pack finished chunk outputs from BONES-SEED flat run into part_000..NNN.npz
    uv run python scripts/retarget/locomotion_sharded.py \\
        --mode packed --pack-only --chunks-dir /path/to/chunks --out-dir /path/to/bones_seed_flat \\
        --clips-json /path/to/manifests/included_clips.json --dataset-key bones_seed_flat
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from emr.io import atomic_savez, atomic_write_json, is_valid_npz


def load_clip_list(clips_json: Path, dataset_key: str | None = None) -> list[str]:
    """Load clip names from ``manifests/included_clips.json`` or a flat JSON list."""
    raw = json.loads(clips_json.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if dataset_key is not None:
        entry = raw["datasets"][dataset_key] if "datasets" in raw else raw[dataset_key]
        return [str(x) for x in (entry["clips"] if isinstance(entry, dict) else entry)]
    if "clips" in raw:
        return [str(x) for x in raw["clips"]]
    raise ValueError(f"Could not extract clip list from {clips_json}; pass --dataset-key")


def pack_chunks(
    chunks_dir: Path,
    out_dir: Path,
    *,
    expected_names: list[str] | None = None,
    per_pack: int = 5000,
) -> dict[str, Any]:
    """Verify shard chunks (0 missing/extra/duplicate/nonfinite) and pack into sorted ``part_*.npz``."""
    statuses = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(chunks_dir.glob("s*/status.json"))]
    if statuses:
        nf_all = [x for s in statuses for x in s.get("nonfinite_moves", [])]
        if nf_all:
            raise ValueError(f"Non-finite moves present in chunks: {nf_all[:10]}")

    loc: dict[str, tuple[Path, int]] = {}
    chunk_files = sorted(chunks_dir.glob("s*/u*.npz"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files matching s*/u*.npz under {chunks_dir}")

    joint_names: np.ndarray | None = None
    fps: float | None = None
    for cf in chunk_files:
        with np.load(cf, allow_pickle=False) as z:
            names = z["names"]
            joint_names = z["joint_names"] if joint_names is None else joint_names
            fps = float(z["fps"]) if fps is None else fps
            for idx, raw_nm in enumerate(names):
                nm = str(raw_nm)
                if nm in loc:
                    raise ValueError(f"Duplicate move across chunks: {nm}")
                loc[nm] = (cf, idx)

    if expected_names is not None:
        exp = set(expected_names)
        missing = sorted(exp - set(loc))
        extra = sorted(set(loc) - exp)
        if missing or extra:
            raise ValueError(f"Chunk move mismatch: missing={len(missing)}, extra={len(extra)}")

    sorted_names = sorted(loc)
    tmp_dir = out_dir.parent / f"_tmp_{out_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    parts_idx: dict[str, dict[str, Any]] = {}
    total_frames = 0
    for k in range(0, len(sorted_names), per_pack):
        pack_names = sorted_names[k : k + per_pack]
        by_cf: dict[Path, list[tuple[int, int]]] = {}
        for pos, nm in enumerate(pack_names):
            cf, idx = loc[nm]
            by_cf.setdefault(cf, []).append((pos, idx))
        q_list: list[np.ndarray | None] = [None] * len(pack_names)
        for cf, pairs in by_cf.items():
            with np.load(cf, allow_pickle=False) as z:
                starts = z["start"]
                lengths = z["length"]
                q_all = z["q"]
                for pos, idx in pairs:
                    s0, length = int(starts[idx]), int(lengths[idx])
                    chunk_q = q_all[s0 : s0 + length].copy()
                    if not np.isfinite(chunk_q).all():
                        raise ValueError(f"Non-finite q in {pack_names[pos]}")
                    q_list[pos] = chunk_q
        qs = [q for q in q_list if q is not None]
        lengths_out = np.array([len(q) for q in qs], dtype=np.int64)
        starts_out = np.concatenate([[0], np.cumsum(lengths_out)[:-1]])
        p_name = f"part_{k // per_pack:03d}.npz"
        atomic_savez(
            tmp_dir / p_name,
            names=np.array(pack_names),
            start=starts_out,
            length=lengths_out,
            q=np.concatenate(qs, axis=0),
            joint_names=joint_names,
            fps=np.float64(fps if fps is not None else 30.0),
        )
        fr = int(lengths_out.sum())
        total_frames += fr
        parts_idx[p_name] = {"moves": len(pack_names), "frames": fr, "first": pack_names[0], "last": pack_names[-1]}

    assert joint_names is not None
    index = {
        "fps": fps,
        "self_collision": statuses[0].get("self_collision", True) if statuses else True,
        "config": statuses[0].get("config") if statuses else None,
        "joint_names": [str(j) for j in joint_names],
        "q": "base xyz (m), base quaternion wxyz, joint angles (rad)",
        "parts": parts_idx,
    }
    atomic_write_json(tmp_dir / "index.json", index, indent=1)
    backup_dir = out_dir.parent / f"_bak_{out_dir.name}.{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    moved_backup = False
    try:
        if out_dir.exists():
            shutil.move(str(out_dir), str(backup_dir))
            moved_backup = True
        shutil.move(str(tmp_dir), str(out_dir))
    except BaseException:
        if moved_backup and backup_dir.exists() and not out_dir.exists():
            shutil.move(str(backup_dir), str(out_dir))
        raise
    if moved_backup and backup_dir.exists():
        shutil.rmtree(backup_dir)
    return {"moves": len(sorted_names), "frames": total_frames, "parts": len(parts_idx)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("clips", "packed"), default="clips")
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--human-model", choices=("smplx", "soma"), default="smplx")
    ap.add_argument("--config", type=Path, default=None, help="optional custom retargeting config JSON")
    ap.add_argument("--in-dir", type=Path, default=None, help="input .npz directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="output directory (or packed destination)")
    ap.add_argument("--chunks-dir", type=Path, default=None, help="chunk staging root for --mode packed")
    ap.add_argument("--clips-json", type=Path, default=None, help="optional JSON clip list (e.g. included_clips.json)")
    ap.add_argument("--dataset-key", default=None, help="dataset key inside --clips-json")
    ap.add_argument("--metadata-csv", type=Path, default=None, help="optional BONES-SEED CSV for length-sorting")
    ap.add_argument("--shard", default="0/1", help="shard spec i/n (default 0/1)")
    ap.add_argument("--chunk", type=int, default=64, help="clips per padded batch (default 64)")
    ap.add_argument("--bucket", type=int, default=64, help="frame padding multiple (default 64)")
    ap.add_argument("--per-pack", type=int, default=5000, help="moves per packed part_*.npz (default 5000)")
    ap.add_argument("--limit", type=int, default=None, help="first N clips of shard (smoke test)")
    ap.add_argument("--max-frames", type=int, default=None, help="slice each clip to first M frames (smoke test)")
    ap.add_argument("--log-every", type=int, default=128)
    ap.add_argument("--ignore-manifest", action="store_true", help="scan *.npz instead of _prep_manifest.json")
    ap.add_argument("--pack-only", action="store_true", help="only merge chunks under --chunks-dir into --out-dir")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="re-solve clips/chunks whose valid output .npz already exists (default: resume and skip)",
    )
    ap.add_argument(
        "--self-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable self-collision avoidance (default on)",
    )
    return ap.parse_args(argv)


def _run_clips(args: argparse.Namespace) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env, set_cpu_device_count
    from emr.solvers.jax_setup import trim_heap

    configure_jax_env()
    set_cpu_device_count(1)
    import jax
    import torch

    torch.set_num_threads(1)
    from emr.human.smplx import load_smplx_npz
    from emr.human.soma import load_soma_npz
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    if args.in_dir is None:
        raise SystemExit("--in-dir is required for --mode clips")
    t_wall = time.perf_counter()
    manifest_path = args.in_dir / "_prep_manifest.json"
    if args.clips_json is not None:
        wanted = set(load_clip_list(args.clips_json, args.dataset_key))
        clips = sorted(c for c in wanted if (args.in_dir / f"{c}.npz").is_file())
        clip_frames = dict.fromkeys(clips, 0)
    elif manifest_path.is_file() and not args.ignore_manifest:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        clip_frames = {
            c["name"]: int(c["frames"]) for c in manifest["clips"] if (args.in_dir / f"{c['name']}.npz").is_file()
        }
        clips = sorted(clip_frames)
    else:
        clips = sorted(p.stem for p in args.in_dir.glob("*.npz"))
        clip_frames = dict.fromkeys(clips, 0)

    if args.human_model == "smplx":
        for c in clips:
            if clip_frames[c] == 0:
                with np.load(args.in_dir / f"{c}.npz", allow_pickle=False) as z:
                    clip_frames[c] = int(z["poses"].shape[0])

    i, n = (int(x) for x in args.shard.split("/"))
    clips = sorted(clips, key=lambda c: (clip_frames[c], c))[i::n]
    if args.limit is not None:
        clips = clips[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out_dir / "_shards"
    shard_dir.mkdir(exist_ok=True)
    loader = load_soma_npz if args.human_model == "soma" else load_smplx_npz
    eng = LocomotionRetargeter(
        args.robot, args.config, human_model=args.human_model, self_collision=args.self_collision
    )
    st: dict[str, Any] = {
        "robot": args.robot,
        "config": eng.config.path,
        "human_model": args.human_model,
        "self_collision": args.self_collision,
        "shard": args.shard,
        "clips_assigned": len(clips),
        "done": 0,
        "frames": 0,
        "solve_s": 0.0,
        "compile_s": 0.0,
        "nonfinite_clips": [],
        "max_limit_viol": 0.0,
        "min_sphere_bottom_mm": 1e9,
    }

    def _eff_len(c: str) -> int:
        length = clip_frames[c]
        return min(length, args.max_frames) if args.max_frames else length

    padded = {c: -(-_eff_len(c) // args.bucket) * args.bucket for c in clips}
    units: list[list[str]] = []
    for c in clips:
        if not units or padded[units[-1][-1]] != padded[c] or len(units[-1]) == args.chunk:
            units.append([])
        units[-1].append(c)

    for u, unit in enumerate(units):
        part = (
            list(unit)
            if args.overwrite
            else [c for c in unit if not is_valid_npz(args.out_dir / f"{c}.npz", required_keys=("q", "meta_json"))]
        )
        if part:
            motions = [loader(args.in_dir / f"{c}.npz") for c in part]
            if args.max_frames:
                motions = [m.slice(0, args.max_frames) for m in motions]
            results = eng.retarget_many(motions, devices=1, bucket=args.bucket)
            batches = {r.timing["batch_index"]: r.timing for r in results}
            st["solve_s"] += sum(t["batch_solve_s"] for t in batches.values())
            st["compile_s"] += sum(t["batch_compile_s"] for t in batches.values())
            for c, res in zip(part, results, strict=True):
                st["frames"] += res.num_frames
                checks = eng.sanity(res.q)
                if int(checks["nonfinite"]) > 0 or not np.isfinite(res.q).all():
                    st["nonfinite_clips"].append(c)
                st["max_limit_viol"] = max(st["max_limit_viol"], float(checks["limit_violation_config"]))
                sb_mm = float(checks.get("sphere_bottom_min", float("nan"))) * 1e3
                if np.isfinite(sb_mm):
                    st["min_sphere_bottom_mm"] = min(st["min_sphere_bottom_mm"], sb_mm)
                res.save(args.out_dir / f"{c}.npz")
        if u + 1 < len(units) and padded[units[u + 1][0]] != padded[unit[0]]:
            for off in getattr(eng, "_offline", {}).values():
                off.compiled.clear()
            jax.clear_caches()
            gc.collect()
            trim_heap()
        st["done"] += len(unit)
        if part and (u + 1 == len(units) or st["done"] // args.log_every != (st["done"] - len(unit)) // args.log_every):
            st["wall_s"] = round(time.perf_counter() - t_wall, 2)
            st["solve_fps"] = round(st["frames"] / max(st["solve_s"], 1e-9), 1)
            atomic_write_json(shard_dir / f"shard_{i}.json", st, indent=1)

    st["solve_fps"] = round(st["frames"] / max(st["solve_s"], 1e-9), 1)
    st["wall_s"] = round(time.perf_counter() - t_wall, 2)
    atomic_write_json(shard_dir / f"shard_{i}.json", st, indent=1)
    print(
        f"DONE [{args.in_dir.name} s{i}/{n}] clips={st['done']} frames={st['frames']:,} "
        f"solve_fps={st['solve_fps']} nonfinite={len(st['nonfinite_clips'])} "
        f"min_sphere_mm={st['min_sphere_bottom_mm']:.2f}",
        flush=True,
    )
    return 0


def _run_packed(args: argparse.Namespace) -> int:
    if args.chunks_dir is None:
        raise SystemExit("--chunks-dir is required for --mode packed")
    expected = load_clip_list(args.clips_json, args.dataset_key) if args.clips_json is not None else None
    if args.pack_only:
        summary = pack_chunks(args.chunks_dir, args.out_dir, expected_names=expected, per_pack=args.per_pack)
        print(
            f"PACKED {summary['moves']:,} moves, {summary['frames']:,} frames -> {summary['parts']} parts",
            flush=True,
        )
        return 0

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env, set_cpu_device_count
    from emr.solvers.jax_setup import trim_heap

    configure_jax_env()
    set_cpu_device_count(1)
    import jax
    import torch

    torch.set_num_threads(1)
    from emr.human.smplx import load_smplx_npz
    from emr.human.soma import load_soma_npz
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    if args.in_dir is None or expected is None:
        raise SystemExit("--in-dir and --clips-json are required for --mode packed solve")
    t_wall = time.perf_counter()
    i, n = (int(x) for x in args.shard.split("/"))
    frames120: dict[str, int] = {}
    if args.metadata_csv is not None and args.metadata_csv.is_file():
        with args.metadata_csv.open(newline="", encoding="utf-8") as f:
            frames120 = {r["move_name"]: int(r["move_duration_frames"]) for r in csv.DictReader(f)}

    def _pad_len(m: str) -> int:
        f30 = -(-frames120[m] // 4) if m in frames120 else args.bucket
        return -(-f30 // args.bucket) * args.bucket

    moves = sorted(expected, key=lambda m: (_pad_len(m), m))[i::n]
    if args.limit is not None:
        moves = moves[: args.limit]
    units: list[list[str]] = []
    for m in moves:
        if not units or _pad_len(units[-1][-1]) != _pad_len(m) or len(units[-1]) == args.chunk:
            units.append([])
        units[-1].append(m)

    shard_dir = args.chunks_dir / f"s{i}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    loader = load_soma_npz if args.human_model == "soma" else load_smplx_npz
    eng = LocomotionRetargeter(
        args.robot, args.config, human_model=args.human_model, self_collision=args.self_collision
    )
    st: dict[str, Any] = {
        "robot": args.robot,
        "config": eng.config.path,
        "human_model": args.human_model,
        "self_collision": args.self_collision,
        "shard": args.shard,
        "moves_assigned": len(moves),
        "done": 0,
        "frames": 0,
        "solve_s": 0.0,
        "nonfinite_moves": [],
        "max_limit_viol": 0.0,
        "min_sphere_bottom_mm": 1e9,
    }

    def _load_unit(unit: list[str]) -> list[Any]:
        return [loader(args.in_dir / f"{m}.npz") for m in unit]

    def _chunk_done(path: Path) -> bool:
        return (not args.overwrite) and is_valid_npz(path, required_keys=("names", "start", "length", "q"))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: dict[int, Any] = {}
        for u, unit in enumerate(units):
            out_npz = shard_dir / f"u{u:04d}.npz"
            if _chunk_done(out_npz):
                st["done"] += len(unit)
                continue
            if u not in pending:
                pending[u] = pool.submit(_load_unit, unit)
            motions = pending.pop(u).result()
            for nxt in range(u + 1, len(units)):
                if not _chunk_done(shard_dir / f"u{nxt:04d}.npz"):
                    pending[nxt] = pool.submit(_load_unit, units[nxt])
                    break
            results = eng.retarget_many(motions, devices=1, bucket=args.bucket)
            batches = {r.timing["batch_index"]: r.timing for r in results}
            st["solve_s"] += sum(t["batch_solve_s"] for t in batches.values())
            qs = []
            for m, res in zip(unit, results, strict=True):
                checks = eng.sanity(res.q)
                if int(checks["nonfinite"]) > 0 or not np.isfinite(res.q).all():
                    st["nonfinite_moves"].append(m)
                st["max_limit_viol"] = max(st["max_limit_viol"], float(checks["limit_violation_config"]))
                sb_mm = float(checks.get("sphere_bottom_min", float("nan"))) * 1e3
                if np.isfinite(sb_mm):
                    st["min_sphere_bottom_mm"] = min(st["min_sphere_bottom_mm"], sb_mm)
                qs.append(np.asarray(res.q, dtype=np.float32))
                st["frames"] += res.num_frames
            lengths = np.array([len(q) for q in qs], dtype=np.int64)
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            atomic_savez(
                out_npz,
                names=np.array(unit),
                start=starts,
                length=lengths,
                q=np.concatenate(qs, axis=0),
                joint_names=np.array(results[0].joint_names),
                fps=np.float64(results[0].fps),
            )
            st["done"] += len(unit)
            if u + 1 < len(units) and _pad_len(units[u + 1][0]) != _pad_len(unit[0]):
                for off in getattr(eng, "_offline", {}).values():
                    off.compiled.clear()
                jax.clear_caches()
                gc.collect()
                trim_heap()
            st["wall_s"] = round(time.perf_counter() - t_wall, 2)
            st["solve_fps"] = round(st["frames"] / max(st["solve_s"], 1e-9), 1)
            atomic_write_json(shard_dir / "status.json", st, indent=1)

    st["wall_s"] = round(time.perf_counter() - t_wall, 2)
    st["solve_fps"] = round(st["frames"] / max(st["solve_s"], 1e-9), 1)
    atomic_write_json(shard_dir / "status.json", st, indent=1)
    print(
        f"DONE packed s{i}/{n}: moves={st['done']} frames={st['frames']:,} nonfinite={len(st['nonfinite_moves'])}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return _run_clips(args) if args.mode == "clips" else _run_packed(args)


if __name__ == "__main__":
    raise SystemExit(main())
