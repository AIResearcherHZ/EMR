import argparse
import fnmatch
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from emr import __version__
from emr.solvers.jax_setup import CompiledCache
from emr.paths import ASSETS_DIR, OUTPUTS_DIR
from metalbrew_source import discover, load_targets

RETARGET_VERSION = f'metalbrew-emr-{__version__}-1'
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
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(f, qpos=q.astype(np.float32), fps=clip.fps, joint_names=solver.joint_names,
                         method='EMR', input_sha256=inputs[robot], source_kind=clip.kind, model_sha256=solver.model_sha256,
                         retarget_version=RETARGET_VERSION, jitter_fixes=jitter_fixes)
                f.close()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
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
    parser.add_argument('--resume', action='store_true', help='same EMR settings and inputs only')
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
                if args.resume and dest.exists():
                    with np.load(dest, allow_pickle=False) as saved:
                        if (saved.get('retarget_version') == RETARGET_VERSION
                                and saved.get('jitter_fixes') == (not args.no_jitter_fixes)
                                and saved.get('input_sha256') == signature):
                            continue
                pending[r] = signature
            if pending:
                yield clip, args.assets, args.output, not args.no_jitter_fixes, pending
        if not matched:
            parser.error('no matching motions')

    totals = {r: {'clips': 0, 'frames': 0, 'solve_seconds': 0.} for r in robots}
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
