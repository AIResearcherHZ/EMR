import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from emr.eval.locomotion import (
    depth_over, direction_angle_deg, finite_diff, joint_jump_frames, joint_limit_violation, velocity_limit_violation,
)
from emr.eval.robot_model import geom_points, load_metalbrew_model, metalbrew_velocity_limits
from emr.paths import ASSETS_DIR, OUTPUTS_DIR


def features(model, q, wrist, torso, geoms=()):
    ids = [[model.body(f'{side}_{link}_link').id for link in ('shoulder_pitch', 'elbow', wrist)]
           for side in ('left', 'right')]
    base = model.body(torso).id
    data = mujoco.MjData(model)
    bones = np.empty((len(q), 2, 2, 3))
    depth = np.zeros(len(q))
    update = mujoco.mj_fwdPosition if geoms else mujoco.mj_kinematics
    for i, row in enumerate(q):
        data.qpos[:] = row
        update(model, data)
        bones[i] = np.diff(data.xpos[ids], axis=1) @ data.xmat[base].reshape(3, 3)
        if geoms:
            depth[i] = max(0., -min(data.geom_xpos[g, 2] + (p @ data.geom_xmat[g].reshape(3, 3)[2] - r).min()
                                    for g, p, r in geoms))
    length = np.linalg.norm(bones, axis=-1, keepdims=True)
    return bones / length, length, depth


def read_q(path, names, model_sha256):
    with np.load(path, allow_pickle=False) as f:
        if 'model_sha256' not in f or f['model_sha256'].item() != model_sha256:
            raise ValueError(f'{path}: motion does not identify the selected MJCF')
        order = list(f['joint_names'])
        return f['qpos'][:, [order.index(n) for n in names]], float(f['fps'])


def summarize(folder, model, names, digest, speeds):
    clips = frames = jumps = positions = velocities = 0
    squares = 0.
    samples = 0
    version = None
    for path in sorted(p for p in folder.rglob('*.npz') if not p.match('.*.tmp.npz')):
        with np.load(path, allow_pickle=False) as f:
            if version is None:
                version = f['retarget_version'].item()
            if (f['retarget_version'].item() != version or f['model_sha256'].item() != digest
                    or tuple(f['joint_names']) != names):
                raise ValueError(f'inconsistent output: {path}')
            q = np.asarray(f['qpos'], dtype=np.float64)
            fps = float(f['fps'])
        if q.shape != (len(q), len(names)) or not len(q) or not np.isfinite(q).all() or not 0 < fps < np.inf:
            raise ValueError(f'invalid motion: {path}')
        clips += 1
        frames += len(q)
        jumps += int(joint_jump_frames(q).sum())
        positions += int(((q < model.jnt_range[:, 0] - 1e-6) | (q > model.jnt_range[:, 1] + 1e-6)).any(axis=1).sum())
        velocities += int((np.abs(np.diff(q, axis=0)) > speeds / fps + 1e-6).any(axis=1).sum())
        jerk = finite_diff(q, 3, fps)
        squares += np.vdot(jerk, jerk)
        samples += jerk.size
    if not clips:
        raise ValueError(f'no motions: {folder}')
    print(folder.name, version, clips, frames, 'jumps position_frames velocity_steps jerk_rms_rad_s3',
          jumps, positions, velocities, np.sqrt(squares / samples) if samples else np.nan, flush=True)


def main():
    parser = argparse.ArgumentParser(description='EMR fixed-base arm metrics against source G1 and optional GMR')
    parser.add_argument('source', type=Path, nargs='?', help='G1 dataset for tracking, omit to summarize all outputs')
    parser.add_argument('baseline', type=Path, nargs='?')
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'any4hdmi_metalbrew')
    parser.add_argument('--assets', type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    if args.source:
        from emr.tasks.mano_opt.evaluate import acceleration_rms, velocity_flips

    src = mujoco.MjModel.from_xml_path(str(args.assets / 'g1/g1_29dof.xml')) if args.source else None
    manifests = {}
    for path in args.source.rglob('manifest.json') if args.source else ():
        manifest = json.loads(path.read_text())
        if 'qpos_names' in manifest and 'motions_subdir' in manifest:
            prefix = path.parent.relative_to(args.source) if path.parent != args.source else Path(path.parent.name)
            manifests[prefix] = (path.parent / manifest['motions_subdir'], manifest)
    for robot in ('MetalBrew_LV1_Dual_Arm', 'Semi_MetalBrew_LV1'):
        dual = robot == 'MetalBrew_LV1_Dual_Arm'
        model, digest = load_metalbrew_model(args.assets / robot / f'{robot}.xml', scene=args.source is not None)
        names = tuple(model.joint(i).name for i in range(model.njnt))
        speeds = metalbrew_velocity_limits(ET.parse(args.assets / robot / f'{robot}.urdf'), names)
        if args.source is None:
            summarize(args.output / robot, model, names, digest, speeds)
            continue
        floor = model.geom('floor').id
        geoms = [(i, *geom_points(model, i)) for i in range(model.ngeom) if model.geom_bodyid[i] and
                 (model.geom_conaffinity[i] & model.geom_contype[floor] or model.geom_contype[i] & model.geom_conaffinity[floor])]
        methods = {'EMR': args.output} if args.baseline is None else {'GMR': args.baseline, 'EMR': args.output}
        totals = np.zeros((len(methods), 11))
        frames = steps = windows = triples = 0
        if args.baseline is None:
            files = sorted((prefix / src_path.relative_to(motions), prefix)
                           for prefix, (motions, _) in manifests.items() for src_path in motions.rglob('*.npz'))
        else:
            files = sorted((ref.relative_to(args.baseline / robot), prefix) for prefix in manifests
                           for ref in (args.baseline / robot / prefix).rglob('*.npz'))
        if not files:
            raise ValueError(f'no matching motions: {robot}')
        for key, prefix in files:
            motions, manifest = manifests[prefix]
            names_src = manifest['qpos_names']
            cols = [names_src.index(n) for n in ('root_tx','root_ty','root_tz','root_qw','root_qx','root_qy','root_qz',
                    *(src.joint(i).name for i in range(1, src.njnt)))]
            with np.load(motions / key.relative_to(prefix)) as f:
                source = f['qpos'][:, cols]
            dirs, _, _ = features(src, source, 'wrist_yaw', 'torso_link')
            n = len(source)
            if not n:
                raise ValueError(f'empty motion: {key}')
            frames += n
            steps += n - 1
            triples += max(n - 2, 0)
            windows += max(n - 3, 0)
            for i, folder in enumerate(methods.values()):
                path = folder / robot / key
                q, fps = read_q(path, names, digest)
                if len(q) != n or not np.isfinite(q).all() or not np.isclose(fps * manifest['timestep'], 1):
                    raise ValueError(f'unpaired: {path}')
                u, length, depth = features(model, q, 'wrist_pitch', 'base_link' if dual else 'waist_pitch_link', geoms)
                wrists = (u * length).sum(axis=2)
                error = np.linalg.norm((dirs * length).sum(axis=2) - wrists, axis=-1)
                totals[i, 9] += acceleration_rms(wrists, fps) ** 2 * max(n - 2, 0)
                totals[i, 10] += velocity_flips(wrists)
                totals[i, :6] += [direction_angle_deg(dirs,u).mean()*n, error.mean()*1000*n,
                                  joint_jump_frames(q).sum(), joint_limit_violation(q,model.jnt_range)['frac']*n,
                                  velocity_limit_violation(q,speeds,fps)['frac']*(n-1), depth_over(depth,.01)['frac']*n]
                totals[i, 6] = max(totals[i, 6], depth.max()*1000)
                totals[i, 7] += abs(direction_angle_deg(u[:,:,0],u[:,:,1])-direction_angle_deg(dirs[:,:,0],dirs[:,:,1])).mean()*n
                jerk = finite_diff(q, 3, fps)
                totals[i, 8] += np.vdot(jerk, jerk)
        for name, values in zip(methods, totals):
            values[:8] /= [frames, frames, frames/100, frames/100, max(steps, 1)/100, frames/100, 1, frames]
            values[8] = np.sqrt(values[8] / (windows * len(names))) if windows else np.nan
            values[9] = np.sqrt(values[9] / triples) if triples else np.nan
            values[10] *= 100 / len(files)
            print(robot, name, len(files), frames,
                  'direction_deg wrist_mm jump_pct position_limit_pct velocity_limit_pct ground_pct ground_max_mm',
                  'elbow_deg jerk_rms_rad_s3 wrist_accel_rms_m_s2 mean_clip_wrist_flip_pct',
                  np.round(values, 6), flush=True)


if __name__ == '__main__':
    main()
