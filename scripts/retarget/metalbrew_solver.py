"""Fixed-base MetalBrew differential IK using EMR's locomotion/teleop solver primitives.

G1: track length-matched elbow and wrist positions and wrist orientation in the
shoulder workspace. OakInk: track the two measured wrist poses only; translate the
initial midpoint to the target's neutral wrist midpoint, preserving hand separation
and subsequent motion. Arm contacts follow the MJCF masks in the fixed shoulder workspace.
On Semi the measured relative waist angles are restored separately within its
limits; they cannot be recruited to compensate an arm error. The head stays still.
"""
from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from emr.eval.robot_model import geom_points, load_metalbrew_model, metalbrew_velocity_limits
from emr.solvers.jax_setup import configure_jax_env, enable_x64

configure_jax_env()
enable_x64()

import jax
import jax.numpy as jnp
from frax.core.robot import Robot

from emr.solvers.block_programs import RowProgram, ScanProgram
from frax.ik import JointLimits
from frax.ik.tasks import FrameTask, JointTask

from emr.tasks.locomotion.config import SelfCollisionSpec
from emr.tasks.locomotion.constraints import (
    AccelSmoothSolver, CapsuleSelfCollision, MultiStepRetargeter, lag_targets, vcap_step_xp,
)
from emr.tasks.locomotion.postfilter import smooth_trajectory


SIDES = ("left", "right")


@jax.tree_util.register_static
class _StepJointLimits(JointLimits):
    """:class:`JointLimits` whose position-barrier gain is capped at ``1 / ref["dt"]``; the velocity bounds are
    untouched."""

    def rows(self, q: jax.Array, ref: dict) -> tuple[jax.Array, jax.Array]:
        dt = ref.get("dt", 1. / SelfCollisionSpec.gain)
        gain = jnp.minimum(self.gain, 1.0 / dt)
        pos = q[self.robot.nq_floating :]
        up, lo = self.upper_idxs, self.lower_idxs
        upper = jnp.minimum(self.v_max[up], gain * (self.q_max[up] - pos[up]))
        lower = jnp.maximum(self.v_min[lo], gain * (self.q_min[lo] - pos[lo]))
        if "step_min" in ref:
            upper = jnp.minimum(upper, (ref["step_max"][up] - pos[up]) / dt)
            lower = jnp.maximum(lower, (ref["step_min"][lo] - pos[lo]) / dt)
        return self.G, jnp.concatenate([upper, -lower])


@jax.tree_util.register_static
class ArmFrameTask(FrameTask):
    def linearize(self, q, ref):
        jacobian, velocity, weights = super().linearize(q, ref)
        return jacobian, velocity / ref.get("dt", 1. / SelfCollisionSpec.gain), weights * jnp.repeat(ref["frame_weight"], 6)


def _vector(a):
    return " ".join(map(str, a))


def _arm_model(mj, urdf, names):
    """Fixed shoulder chains in the actual MJCF zero pose. The vendor URDF has
    different link lengths; use its velocity/effort limits, not its origins."""
    data = mujoco.MjData(mj)
    mujoco.mj_kinematics(mj, data)
    model = ET.Element("robot", name="metalbrew_arms")
    ET.SubElement(model, "link", name="base").append(urdf.find("link[@name='base_link']/inertial"))
    arm_bodies = {int(mj.jnt_bodyid[mj.joint(n).id]) for n in names}
    for name in names:
        i = mj.joint(name).id
        b = mj.jnt_bodyid[i]
        p = mj.body_parentid[b]
        p = p if p in arm_bodies else 0
        rp, rb = data.xmat[[p, b]].reshape(2, 3, 3)
        child = mj.body(b).name
        link = ET.SubElement(model, "link", name=child)
        link.append(urdf.find(f"link[@name='{child}']/inertial"))
        joint = ET.SubElement(model, "joint", name=name, type="revolute")
        ET.SubElement(joint, "parent", link=mj.body(p).name if p else "base")
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz=_vector(rp.T @ (data.xpos[b] - data.xpos[p])),
                      rpy=_vector(Rotation.from_matrix(rp.T @ rb).as_euler("xyz")))
        ET.SubElement(joint, "axis", xyz=_vector(mj.jnt_axis[i]))
        limits = urdf.find(f"joint[@name='{name}']/limit").attrib.copy()
        lo, hi = mj.jnt_range[i]
        ET.SubElement(joint, "limit", {**limits, "lower": str(lo), "upper": str(hi)})
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "arms.urdf"
        ET.ElementTree(model).write(path, encoding="utf-8", xml_declaration=True)
        return Robot(str(path), joint_ordering=names, floating_base=None)


@jax.tree_util.register_static
class _ArmCapsules(CapsuleSelfCollision):
    def distances(self, joint_tfs):
        return super().distances(jnp.concatenate((joint_tfs, jnp.eye(4)[None])))

    def _rows_for(self, joint_tfs, jv, jw, *args):
        return super()._rows_for(
            jnp.concatenate((joint_tfs, jnp.eye(4)[None])),
            jnp.concatenate((jv, jnp.zeros_like(jv[:1]))),
            jnp.concatenate((jw, jnp.zeros_like(jw[:1]))), *args,
        )


def _arm_collisions(mj, arm):
    data = mujoco.MjData(mj)
    mujoco.mj_fwdPosition(mj, data)
    frames = {mj.jnt_bodyid[mj.joint(name).id]: i for i, name in enumerate(arm.joint_names)}
    bodies = mj.geom_bodyid
    pairs = [(a, b) for a, b in combinations(range(mj.ngeom), 2)
             if (bodies[a] in frames or bodies[b] in frames)
             and bodies[a] != bodies[b] and mj.body_parentid[bodies[b]] != bodies[a]
             and mj.body_parentid[bodies[a]] != bodies[b]
             and (mj.geom_contype[a] & mj.geom_conaffinity[b] or mj.geom_contype[b] & mj.geom_conaffinity[a])]
    geoms = sorted({g for pair in pairs for g in pair})
    indices = {g: i for i, g in enumerate(geoms)}
    starts, ends, radii = [], [], []
    for g in geoms:
        points, radius = geom_points(mj, g)
        points = points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        body = bodies[g]
        if body in frames:
            points = (points - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        center = points.mean(axis=0)
        delta = points - center
        axis = np.linalg.eigh(delta.T @ delta)[1][:, -1]
        along = delta @ axis
        radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
        outer = np.max(radial + radius)
        reach = np.sqrt(np.maximum((outer - radius) ** 2 - radial ** 2, 0.))
        start, end = (along + reach).min(), (along - reach).max()
        starts.append(center + min(start, end) * axis)
        ends.append(center + end * axis)
        radii.append(outer)
    caps = _ArmCapsules(arm, [frames.get(bodies[g], len(frames)) for g in geoms], starts, ends, radii,
                        [(indices[a], indices[b]) for a, b in pairs],
                        max_rows=SelfCollisionSpec.max_rows, gain=SelfCollisionSpec.gain)
    neutral = arm.joint_to_world_transforms(jnp.zeros(arm.nq))
    caps.offset += np.minimum(np.asarray(caps.distances(neutral)[0]), 0.)
    return caps


class MetalBrewSolver:
    """Reusable compiled solver. ``solve(load_targets(...))`` returns MJCF qpos order."""

    def __init__(self, robot: str, assets: Path, jitter_fixes: bool = True):
        self.cap_smoothing = robot == "MetalBrew_LV1_Dual_Arm"
        self.first_frame_prior = jitter_fixes and robot == "Semi_MetalBrew_LV1"
        stem = Path(assets) / robot / robot
        mj, self.model_sha256 = load_metalbrew_model(stem.with_suffix(".xml"))
        urdf = ET.parse(stem.with_suffix(".urdf"))
        if mj.nq != mj.njnt or not np.all(mj.jnt_type == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("expected the standard fixed-base, hinge-only MetalBrew MJCF")
        self.joint_names = tuple(mj.joint(i).name for i in range(mj.njnt))
        arms = [n for n in self.joint_names if n.startswith(("left_", "right_"))]
        arm = _arm_model(mj, urdf, arms)
        self.arm_cols = [self.joint_names.index(n) for n in arm.joint_names]
        self.waist_cols = [self.joint_names.index(n) for n in
                           ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") if n in self.joint_names]
        self.waist_bounds = mj.jnt_range[self.waist_cols]
        self.bounds = mj.jnt_range.copy()
        self.speed = metalbrew_velocity_limits(urdf, self.joint_names)
        ids = np.array([[arm.joint_name_to_index[f"{side}_{part}_joint"] for side in SIDES]
                        for part in ("shoulder_pitch", "elbow", "wrist_pitch")])
        t0 = np.asarray(arm.joint_to_world_transforms(jnp.zeros(arm.nq)))[ids]
        self.shoulders, elbow, wrist = t0[..., :3, 3]
        self.upper = np.linalg.norm(elbow - self.shoulders, axis=-1)[:, None]
        self.fore = np.linalg.norm(wrist - elbow, axis=-1)[:, None]
        self.reach = .985 * (self.upper + self.fore)
        self.center = wrist.mean(axis=0)
        self.basis = np.diag([1., -1., -1.]) if self.shoulders[0, 1] < self.shoulders[1, 1] else np.eye(3)
        self.wrist_offset = self.basis.T @ t0[2, :, :3, :3]
        self._build_program(arm, ids[[2, 1]].ravel(), _arm_collisions(mj, arm))

    def _build_program(self, arm, ids, caps):
        task = ArmFrameTask(arm, ids, weight_rot=[.06, .06, 0., 0.])
        limits = _StepJointLimits(arm, v_max=self.speed[self.arm_cols], gain=1e6)
        smoothing = dict(regularization=8e-4, accel_weight=2e-3)
        solver = AccelSmoothSolver(arm, [task], [limits, caps], **smoothing)
        mask = np.asarray(arm.velocity_mask, dtype=bool)
        cap = dict(v_max=limits.v_max, chain=mask | mask.T, near=.9, decay=.85,
                   weight=smoothing["accel_weight"], root_weight=smoothing["accel_weight"])

        def reference(row, dt, elbow_weight):
            pos, rot = row
            return dict(frame_pos=pos, frame_rmat=jnp.concatenate([rot, jnp.broadcast_to(jnp.eye(3), (2, 3, 3))]),
                        frame_weight=jnp.array([1., 1., elbow_weight, elbow_weight]), dt=dt)

        posture = JointTask(arm, np.arange(arm.nv), "neutral", weight=.008, gain=30)
        prior_solver = AccelSmoothSolver(arm, [task, posture], [limits, caps], **smoothing)

        correction = MultiStepRetargeter(
            solver, preprocess=None, initial_q=None, converge_dt=1. / caps.gain,
            sc_correct=dict(caps=caps, frame_joints=ids, steps=SelfCollisionSpec.correction_steps,
                            tol=SelfCollisionSpec.correction_tol, dt=1. / caps.gain),
        )
        self._distance = RowProgram(lambda q: caps.distances(arm.joint_to_world_transforms(q))[0].min(),
                                    (np.zeros(arm.nq),))

        def initial(row, elbow_weight, use_prior):
            dt = 1. / 30
            first = prior_solver if use_prior else solver
            state = first.init(jnp.zeros(arm.nq))
            ref = reference(row, dt, elbow_weight)
            ref["neutral"] = jnp.zeros(arm.nq)
            state = correction.sc_correct_steps(first.converge(state, ref, 45, dt, 1e-3)[0], ref)
            return state._replace(q=jnp.clip(state.q, limits.q_min, limits.q_max))

        def step(carry, row, dt, elbow_weight):
            state, prev_v, activity, prev_pos, prev_rot = carry
            ref = {**reference(row, dt, elbow_weight), "v_ref": prev_v}
            if self.cap_smoothing:
                activity, weight = vcap_step_xp(prev_v[None], activity, cap, arm.nv_floating)
                ref.update(lam_local=weight, v_ref_local=prev_v)
            pos, rot = ref["frame_pos"], ref["frame_rmat"]
            transforms = arm.joint_to_world_transforms(state.q)[ids]
            ref["frame_pos"], ref["frame_rmat"] = lag_targets(transforms, prev_pos, prev_rot, pos, rot, .5)
            ref["frame_weight"] *= np.sqrt(2.)
            nxt, _, _ = solver.step(state, ref, dt)
            ref.update(step_min=state.q + dt * limits.v_min, step_max=state.q + dt * limits.v_max)
            nxt = correction.sc_correct_steps(nxt, ref)
            nxt = nxt._replace(q=jnp.clip(nxt.q, jnp.maximum(ref["step_min"], limits.q_min),
                                          jnp.minimum(ref["step_max"], limits.q_max)))
            return (nxt, (nxt.q - state.q) / dt, activity, pos, rot), nxt.q

        self._init = jax.jit(initial, static_argnums=2)
        self._zero_v = np.zeros(arm.nv)
        row = (np.zeros((4, 3)), np.zeros((2, 3, 3)))
        carry = solver.init(self._zero_v), self._zero_v, self._zero_v, row[0], np.zeros((4, 3, 3))
        self._scan = ScanProgram(step, carry, row, consts=(1./30, .8))

    def solve(self, clip) -> np.ndarray:
        """Fit one source clip, resetting the first-frame pose and QP warm start."""
        has_elbows = clip.elbows is not None
        if has_elbows:
            u = (clip.elbows - clip.shoulders) @ self.basis.T
            f = (clip.wrists - clip.elbows) @ self.basis.T
            e = self.shoulders + u * (self.upper / np.linalg.norm(u, axis=-1, keepdims=True))
            w = e + f * (self.fore / np.linalg.norm(f, axis=-1, keepdims=True))
        else:
            w = self.center + (clip.wrists - clip.wrists[0].mean(axis=0)) @ self.basis.T
            e = np.broadcast_to(self.shoulders, w.shape)  # zero-weight rows; no inferred elbows
        offset = w - self.shoulders
        w = self.shoulders + offset * (self.reach / np.maximum(self.reach, np.linalg.norm(offset, axis=-1, keepdims=True)))
        pos = np.concatenate((w, e), axis=1).astype(np.float64, copy=False)
        rot = self.basis @ clip.rotations @ self.wrist_offset
        elbow_weight = .8 if has_elbows else 0.
        dt = 1. / float(clip.fps)
        state = self._init((pos[0], rot[0]), elbow_weight, self.first_frame_prior and not has_elbows)
        first_rot = np.concatenate((rot[0], np.broadcast_to(np.eye(3), (2, 3, 3))))
        _, rest = self._scan((state, self._zero_v, self._zero_v, pos[0], first_rot), (pos[1:], rot[1:]), dt, elbow_weight)
        poses = np.zeros((len(pos), 7 + len(self.joint_names)))
        poses[:, 3] = 1
        q = poses[:, 7:]
        q[0, self.arm_cols] = state.q
        q[1:, self.arm_cols] = rest
        if self.waist_cols and clip.waist is not None:
            waist = np.clip(clip.waist, *self.waist_bounds.T)
            cap = self.speed[self.waist_cols] * dt
            if (np.abs(np.diff(waist, axis=0)) > cap).any():
                for i in range(1, len(waist)):
                    waist[i] = np.clip(waist[i], waist[i-1] - cap, waist[i-1] + cap)
            q[:, self.waist_cols] = waist
        window = max(3, 2 * round(.15 * clip.fps - .5) + 1)
        filtered, _ = smooth_trajectory(poses, *self.bounds.T, max_step=self.speed * dt, window=window,
                                        self_distance=lambda rows: self._distance(rows[:, 7:][:, self.arm_cols]))
        return filtered[:, 7:]
