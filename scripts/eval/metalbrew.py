import argparse
from pathlib import Path

import mujoco
import numpy as np

from emr.eval.locomotion import (
    depth_over, direction_angle_deg, joint_jump_frames, joint_limit_violation, velocity_limit_violation,
)
from emr.eval.robot_model import geom_points, load_metalbrew_model, velocity_limits_from_urdf
from emr.paths import ASSETS_DIR, OUTPUTS_DIR


def features(model, q, wrist, torso, geoms=()):
    ids = [[model.body(f'{side}_{link}_link').id for link in ('shoulder_pitch', 'elbow', wrist)]
           for side in ('left', 'right')]
    base = model.body(torso).id
    data = mujoco.MjData(model)
    bones = np.empty((len(q), 2, 2, 3))
    depth = np.zeros(len(q))
    for i, row in enumerate(q):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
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


def main():
    parser = argparse.ArgumentParser(description='EMR fixed-base arm metrics against source G1 and GMR')
    parser.add_argument('source', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'any4hdmi_metalbrew')
    parser.add_argument('--assets', type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    import json
    src = mujoco.MjModel.from_xml_path(str(args.assets / 'g1/g1_29dof.xml'))
    manifests = {}
    for path in args.source.rglob('manifest.json'):
        manifest = json.loads(path.read_text())
        if 'qpos_names' in manifest and 'motions_subdir' in manifest:
            prefix = path.parent.relative_to(args.source) if path.parent != args.source else Path(path.parent.name)
            manifests[prefix] = (path.parent / manifest['motions_subdir'], manifest)
    for robot in ('MetalBrew_LV1_Dual_Arm', 'Semi_MetalBrew_LV1'):
        dual = robot == 'MetalBrew_LV1_Dual_Arm'
        model, digest = load_metalbrew_model(args.assets / robot / f'{robot}.xml', scene=True)
        names = tuple(model.joint(i).name for i in range(model.njnt))
        speeds = velocity_limits_from_urdf(args.assets / robot / f'{robot}.urdf', names)
        floor = model.geom('floor').id
        geoms = [(i, *geom_points(model, i)) for i in range(model.ngeom) if model.geom_bodyid[i] and
                 (model.geom_conaffinity[i] & model.geom_contype[floor] or model.geom_contype[i] & model.geom_conaffinity[floor])]
        totals = np.zeros((2, 8)); frames = steps = 0
        # OakInk measures wrists only, so it has no source G1 elbow-direction metric.
        files = sorted((ref, prefix) for prefix in manifests
                       for ref in (args.baseline / robot / prefix).rglob('*.npz'))
        if not files:
            raise ValueError(f'no baseline: {robot}')
        for ref, prefix in files:
            key = ref.relative_to(args.baseline / robot)
            motions, manifest = manifests[prefix]
            names_src = manifest['qpos_names']
            cols = [names_src.index(n) for n in ('root_tx','root_ty','root_tz','root_qw','root_qx','root_qy','root_qz',
                    *(src.joint(i).name for i in range(1, src.njnt)))]
            with np.load(motions / key.relative_to(prefix)) as f:
                source = f['qpos'][:, cols]
            dirs, _, _ = features(src, source, 'wrist_yaw', 'torso_link')
            n = len(source); frames += n; steps += n-1
            for i, path in enumerate((ref, args.output / robot / key)):
                q, fps = read_q(path, names, digest)
                if len(q) != n or not np.isclose(fps * manifest['timestep'], 1):
                    raise ValueError(f'unpaired: {path}')
                u, length, depth = features(model, q, 'wrist_pitch', 'base_link' if dual else 'waist_pitch_link', geoms)
                error = np.linalg.norm(((dirs-u)*length).sum(axis=2), axis=-1)
                totals[i, :6] += [direction_angle_deg(dirs,u).mean()*n, error.mean()*1000*n,
                                  joint_jump_frames(q).sum(), joint_limit_violation(q,model.jnt_range)['frac']*n,
                                  velocity_limit_violation(q,speeds,fps)['frac']*(n-1), depth_over(depth,.01)['frac']*n]
                totals[i, 6] = max(totals[i, 6], depth.max()*1000)
                totals[i, 7] += abs(direction_angle_deg(u[:,:,0],u[:,:,1])-direction_angle_deg(dirs[:,:,0],dirs[:,:,1])).mean()*n
        for name, values in zip(('GMR','EMR'), totals):
            values /= [frames,frames,frames/100,frames/100,steps/100,frames/100,1,frames]
            print(robot,name,len(files),frames,'direction_deg wrist_mm jump_pct position_limit_pct velocity_limit_pct ground_pct ground_max_mm elbow_deg',np.round(values,4),flush=True)


if __name__ == '__main__':
    main()
