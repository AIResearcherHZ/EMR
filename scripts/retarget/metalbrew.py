import argparse
import fnmatch
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from emr import __version__
from emr.io import atomic_savez
from emr.paths import ASSETS_DIR, OUTPUTS_DIR
from emr.solvers.jax_setup import CompiledCache
from metalbrew_source import discover, load_targets

RETARGET_VERSION = f'metalbrew-emr-{__version__}-2'
ROBOTS = ('MetalBrew_LV1_Dual_Arm', 'Semi_MetalBrew_LV1')


SOLVERS = CompiledCache(len(ROBOTS))


def solver_for(robot, assets, jitter_fixes):
    key = robot, assets, jitter_fixes
    solver = SOLVERS.lookup(key)
    if solver is None:
        from metalbrew_solver import MetalBrewSolver
        SOLVERS.make_room()
        solver = SOLVERS[key] = MetalBrewSolver(*key)
    return solver


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def reusable(path, signature, jitter_fixes, clip, model_sha256):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            if (saved['retarget_version'].item() != RETARGET_VERSION or saved['jitter_fixes'].item() != jitter_fixes
                    or saved['input_sha256'].item() != signature or saved['model_sha256'].item() != model_sha256
                    or saved['method'].item() != 'EMR' or saved['source_kind'].item() != clip.kind
                    or saved['fps'].item() != clip.fps):
                return False
            q = saved['qpos']
            return q.ndim == 2 and q.size > 0 and q.shape[1] == len(saved['joint_names']) and np.isfinite(q).all()
    except (BadZipFile, EOFError, KeyError, OSError, ValueError, TypeError):
        return False


def convert(job):
    clip, assets, output, jitter_fixes, inputs = job
    targets = load_targets(clip, assets)
    result = []
    for robot in inputs:
        solver = solver_for(robot, assets, jitter_fixes)
        start = perf_counter()
        q = np.asarray(solver.solve(targets))
        elapsed = perf_counter() - start
        if q.shape != (len(targets.wrists), len(solver.joint_names)) or not len(q) or not np.isfinite(q).all():
            raise ValueError(f'{robot}/{clip.relative}: invalid solution {q.shape}')
        dest = output / robot / clip.relative
        atomic_savez(dest, qpos=q.astype(np.float32), fps=clip.fps, joint_names=solver.joint_names,
                     method='EMR', input_sha256=inputs[robot], source_kind=clip.kind, model_sha256=solver.model_sha256,
                     retarget_version=RETARGET_VERSION, jitter_fixes=jitter_fixes)
        result.append((robot, len(q), elapsed))
    return result


def parallel_batches(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(convert, job) for job in islice(jobs, workers * 2)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
            pending.update(pool.submit(convert, job) for job in islice(jobs, len(done)))


def main():
    parser = argparse.ArgumentParser(description='EMR fixed-base Any4HDMI → MetalBrew')
    parser.add_argument('source', type=Path)
    parser.add_argument('--robot', choices=ROBOTS, action='append')
    parser.add_argument('--assets', type=Path, default=ASSETS_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'any4hdmi_metalbrew')
    parser.add_argument('--pattern', default='*')
    parser.add_argument('--paired-with', type=Path, help='only source clips with matching baseline files')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--no-jitter-fixes', action='store_true', help='disable the Semi OakInk first-frame posture prior')
    parser.add_argument('--overwrite', action='store_true', help='recompute even matching outputs')
    args = parser.parse_args()
    robots = tuple(dict.fromkeys(args.robot)) if args.robot else ROBOTS
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.assets = args.assets.resolve()
    models = {r: (digest(args.assets / r / f'{r}.xml'), digest(args.assets / r / f'{r}.urdf')) for r in robots}

    def jobs():
        g1 = None
        matched = 0
        for clip in discover(args.source.resolve()):
            if not fnmatch.fnmatchcase(str(clip.relative), args.pattern):
                continue
            selected = [r for r in robots if args.paired_with is None or (args.paired_with / r / clip.relative).is_file()]
            matched += len(selected)
            if not selected:
                continue
            if clip.kind == 'g1' and g1 is None:
                g1 = digest(args.assets / 'g1/g1_29dof.xml')
            meta = g1 if clip.kind == 'g1' else digest(clip.path.with_name('metadata.json'))
            source = (clip.kind, clip.fps, clip.columns, clip.width, digest(clip.path), meta)
            pending = {}
            for r in selected:
                signature = sha256(json.dumps((source, models[r])).encode()).hexdigest()
                dest = args.output / r / clip.relative
                if not args.overwrite and reusable(dest, signature, not args.no_jitter_fixes, clip, models[r][0]):
                    totals[r]['skipped'] += 1
                    continue
                pending[r] = signature
            if pending:
                yield clip, args.assets, args.output, not args.no_jitter_fixes, pending
        if not matched:
            parser.error('no matching motions')

    totals = {r: {'clips': 0, 'skipped': 0, 'frames': 0, 'solve_seconds': 0.} for r in robots}
    start = perf_counter()
    batches = map(convert, jobs()) if args.workers == 1 else parallel_batches(jobs(), args.workers)
    for i, batch in enumerate(batches, 1):
        for r, frames, elapsed in batch:
            t = totals[r]
            t['clips'] += 1
            t['frames'] += frames
            t['solve_seconds'] += elapsed
        if i % 200 == 0:
            print(f'{i} clips', flush=True)
    print(json.dumps({'method': 'EMR', 'written': totals, 'wall_seconds': perf_counter() - start}, indent=2))


if __name__ == '__main__':
    main()
