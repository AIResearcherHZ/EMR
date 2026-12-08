"""Config-driven whole-body retargeting on frax differential IK.

:class:`LocomotionRetargeter` turns a :class:`~extreme_motion_retargeting.tasks.locomotion.config.LocomotionConfig`
and a :class:`~extreme_motion_retargeting.robots.humanoid.HumanoidModel` into frax objects, the same
structure as frax's ``examples/ik/lafan1/lafan1_g1.py``:

* a :class:`frax.ik.FrameTask` over the tracked links (one gain, per-link position / rotation
  weights), fed by a ``preprocess`` that scales the human joint poses to the robot;
* :class:`frax.ik.JointLimits` (with per-joint overrides), :class:`frax.ik.FloorConstraint` on the
  robot's collision spheres and, for feet with floor points, a
  :class:`~extreme_motion_retargeting.tasks.locomotion.constraints.PointFloorConstraint` on those
  points; when switched on, self-collision avoidance (one row per link pair,
  :class:`~extreme_motion_retargeting.tasks.locomotion.constraints.LinkPairSelfCollision`, or frax's
  :class:`frax.ik.SelfCollisionConstraint` on sphere pairs);
* the no-slip stance task (:class:`~extreme_motion_retargeting.tasks.locomotion.constraints.NoSlipTask`)
  when the config's ``contact_lock`` enables it;
* a :class:`frax.ik.DiffIKSolver` with per-joint velocity damping, wrapped in a
  :class:`frax.ik.Retargeter` (converges on the first frame, then ``steps_per_frame`` IK steps per
  frame in a ``lax.scan``), run by :class:`frax.ik.OfflineRetargeter` on one or more CPU devices.

Per clip the frames are a pytree ``{"poses": [T, m, 7], "params": [T, 3]}``: the human poses
(position, wxyz quaternion) of the tracked joints (plus the hip-center joints when they are not
tracked) and the clip's ``(leg_scale, upper_scale, floor_dz)``, repeated per frame. The scales live
in the data rather than in the compiled function, so clips of different subjects share one
compilation and one batch.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, HumanoidModel, load_humanoid
from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env
from extreme_motion_retargeting.tasks.locomotion.config import LocomotionConfig, load_locomotion_config
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

configure_jax_env()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class ClipParams:
    """Per-clip scaling of the human motion to the robot."""

    leg_scale: float
    upper_scale: float
    floor_dz: float
    human_leg: float | None = None
    human_upper: float | None = None
    human_ankle_height: float | None = None

    def vector(self) -> np.ndarray:
        return np.array([self.leg_scale, self.upper_scale, self.floor_dz], dtype=np.float64)

    def to_dict(self) -> dict[str, float | None]:
        return {k: (None if v is None else float(v)) for k, v in self.__dict__.items()}


def contact_intervals(mask: np.ndarray, min_frames: int = 1) -> list[tuple[int, int]]:
    """``[start, stop)`` runs of True in a 1-D mask, at least ``min_frames`` long."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= min_frames]


def contact_weights(contact: np.ndarray, min_frames: int = 3, blend_frames: int = 3,
                    ramp_in_frames: int = 0, gate: np.ndarray | None = None) -> np.ndarray:
    """Contact weights ``[T, F]`` in [0, 1] of the contacts of at least ``min_frames`` frames: 1 to
    the end of each contact, then a cosine ramp down over ``blend_frames`` frames after it (so the
    lag the no-slip task builds up is made up once the foot is off the floor). With ``ramp_in_frames``
    the weight also ramps up (cosine) over the first frames of each contact instead of jumping to 1.
    ``gate [T, F]`` (in [0, 1], optional) multiplies the weight inside each contact from the contact's frame of
    largest gate on (the push-off side; the landing side keeps its weight), and the ramp after it starts from the
    contact's last gated weight (see :meth:`LocomotionRetargeter.contact_gate`)."""
    t = len(contact)
    out = np.zeros(contact.shape, dtype=np.float64)
    k = max(blend_frames, 0)
    down = 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / (k + 1))
    r = max(ramp_in_frames, 0)
    up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 1) / (r + 1))
    for f in range(contact.shape[1]):
        for a, b in contact_intervals(contact[:, f], min_frames):
            inside = np.ones(b - a)
            n = min(r, b - a)
            inside[:n] = up[:n]
            if gate is None:
                w = np.concatenate([inside, down])
            else:
                g = np.array(gate[a:b, f], dtype=np.float64)
                g[:int(np.argmax(g))] = 1.0
                inside = inside * g
                w = np.concatenate([inside, inside[-1] * down])
            e = min(b + k, t)
            out[a:e, f] = np.maximum(out[a:e, f], w[:e - a])
    return out


def farthest_points(points: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` of ``points [P, 3]`` by farthest-point sampling from the first point (all
    when ``k`` is 0 or at least ``P``)."""
    pts = np.asarray(points, dtype=np.float64)
    if k <= 0 or k >= len(pts):
        return np.arange(len(pts))
    idx = [0]
    d = np.linalg.norm(pts - pts[0], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    return np.array(idx)


def chain_length(points: Sequence[np.ndarray]) -> float:
    """Length of the polyline through ``points``."""
    pts = np.stack(points)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


class LocomotionRetargeter:
    """Human body motion -> humanoid configurations, by frax differential IK.

    Args:
        robot: registry name (``"unitree_g1"``), robot config path or a built :class:`HumanoidModel`.
        config: a :class:`LocomotionConfig`, a config path, or None for the registered config of
            ``(human_model, robot)``.
        human_model: human model of the registered config (when ``config`` is None; default SOMA, the
            licence-free body model EMR's locomotion uses first).
        self_collision: the self-collision CBF (on by default; needs a sphere set with self-collision pairs, whose
            link pairs the capsules of the registered configs use too). False turns it off.
        spheres: collision sphere set of the robot config (default its ``default_spheres``).
        floor: override the config's floor constraint switch.
    """

    def __init__(self, robot: str | HumanoidModel = "unitree_g1", config: LocomotionConfig | str | Path | None = None,
                 human_model: str = "soma", self_collision: bool = True, spheres: str | None = None,
                 floor: bool | None = None) -> None:
        if config is None:
            name = robot.name if isinstance(robot, HumanoidModel) else HumanoidConfig.load(robot).name
            config = load_locomotion_config(human_model, name)
        elif not isinstance(config, LocomotionConfig):
            config = load_locomotion_config(config)
        extra = config.self_collision.extra_pairs if self_collision else ()
        if isinstance(robot, HumanoidModel):
            have = {tuple(sorted(p)) for p in robot.config.pairs_for(robot.spheres)}
            # A built model without the config's extra pairs is rebuilt from its config and sphere set.
            missing = [p for p in extra if tuple(sorted(p)) not in have]
            rebuild = missing and robot.spheres is not None  # no collision model: the check below raises
            self.model = load_humanoid(robot.config, robot.spheres, extra_pairs=extra) if rebuild else robot
        else:
            self.model = load_humanoid(robot, spheres, extra_pairs=extra)
        self.config = config
        self.self_collision = bool(self_collision)
        self.floor = config.floor.constraint if floor is None else bool(floor)
        self._offline: dict[tuple[float, int, int], Any] = {}
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        from frax.ik import (
            DiffIKSolver,
            FloorConstraint,
            FrameTask,
            JointLimits,
            Retargeter,
            SelfCollisionConstraint,
        )
        from frax.utils.rotation_utils import quat_wxyz_to_rmat, rmat_to_quat_wxyz

        cfg, model = self.config, self.model
        robot = model.robot
        frames = cfg.frames
        n = len(frames)
        # Human joints of the pose array: the tracked frames, then hip-center joints not tracked.
        pos_names = [f.human for f in frames]
        rot_names = [f.rot_joint for f in frames]
        aux = [h for h in cfg.scaling.hip_center if h not in pos_names]
        self.pose_joints = tuple(pos_names + aux)
        self.pose_rot_joints = tuple(rot_names + aux)
        hip_idx = np.array([self.pose_joints.index(h) for h in cfg.scaling.hip_center])
        root = cfg.root_frame
        if frames[root].robot != model.config.root_link:
            raise ValueError(f"the 'root' frame tracks {frames[root].robot}, not the root link "
                             f"{model.config.root_link}")
        leg_rows = np.array([i for i, f in enumerate(frames) if f.position == "leg"], dtype=int)
        root_rows = [i for i, f in enumerate(frames) if f.position == "root"]
        rot_offsets = np.stack([f.rot_offset_matrix() for f in frames])
        tfs0 = model.zero_pose_transforms()
        root_tf = tfs0[model.link_joint_index(model.config.root_link)]
        hip_center = model.link_position(cfg.scaling.robot_hip_center, tfs0)
        root_offset = root_tf[:3, :3].T @ (root_tf[:3, 3] - hip_center)
        self.root_offset = root_offset
        self._root_target_spec = (hip_idx, root, rot_offsets[root], root_offset)
        self._robot_lengths = tuple(
            float(np.mean([chain_length([model.link_position(p, tfs0) for p in c]) for c in spec.robot]))
            for spec in (cfg.scaling.leg, cfg.scaling.upper))

        def preprocess(frame: dict[str, jax.Array]) -> dict[str, jax.Array]:
            """Human poses [m, 7] and the clip params -> FrameTask targets (frax's reference keys)."""
            poses, params = frame["poses"], frame["params"]
            leg, upper, dz = params[0], params[1], params[2]
            pos = poses[:n, :3]
            rmats = jax.vmap(quat_wxyz_to_rmat)(poses[:n, 3:]) @ rot_offsets
            hips = jnp.mean(poses[hip_idx, :3], axis=0)
            targets = leg * hips + upper * (pos - hips)
            for i in root_rows:
                targets = targets.at[i].set(leg * hips + rmats[i] @ root_offset)
            if len(leg_rows):
                targets = targets.at[leg_rows].set(leg * pos[leg_rows])
            drop = jnp.zeros(3, dtype=targets.dtype).at[2].set(dz)
            ref = {"frame_pos": targets - drop, "frame_rmat": rmats}
            if "contact" in frame:
                ref["contact"] = frame["contact"]
            if "root_vel" in frame:
                ref["root_vel"] = frame["root_vel"]
            return ref

        def initial_q(frame: dict[str, jax.Array]) -> jax.Array:
            """The robot's default joints with the root at the first target root pose."""
            ref = preprocess(frame)
            q = jnp.asarray(robot.default_configuration).at[:3].set(ref["frame_pos"][root])
            return q.at[3:7].set(rmat_to_quat_wxyz(ref["frame_rmat"][root]))

        task = FrameTask(
            robot, [model.link_joint_index(f.robot) for f in frames], gain_pos=cfg.gain, gain_rot=cfg.gain,
            weight_pos=np.array([f.pos_weight for f in frames]), weight_rot=np.array([f.rot_weight for f in frames]))
        q_min = np.array(robot.actuated_joint_lower_limits, dtype=float)
        q_max = np.array(robot.actuated_joint_upper_limits, dtype=float)
        for name, (lo, hi) in cfg.joint_limit_overrides.items():
            i = model.joint_index(name) - robot.nv_floating
            if lo < q_min[i] or hi > q_max[i]:
                warnings.warn(f"{cfg.name}: the limits of {name} [{lo}, {hi}] exceed the robot's "
                              f"[{q_min[i]}, {q_max[i]}]", stacklevel=2)
            q_min[i], q_max[i] = lo, hi
        self.q_min, self.q_max = q_min, q_max
        self.sc_offset: np.ndarray | None = None  # zero-pose overlap of each sphere pair (zero_pose_clearance)
        # selection "capsules": the sanity check measures the capsules (the geometry the CBF holds apart), as
        # h + sc_caps_shift = distance - radii - zero-pose overlap of each capsule pair
        self.sc_caps: Any = None
        self.sc_caps_shift: Any = 0.0
        v_max = np.array(robot.actuated_joint_max_velocities, dtype=float)
        for name, v in cfg.joint_velocity_overrides.items():
            i = model.joint_index(name) - robot.nv_floating
            if v > v_max[i]:  # an override may only lower the robot's limit: the actuator cannot go faster
                warnings.warn(f"{cfg.name}: the velocity override of {name} ({v} rad/s) exceeds the robot's limit "
                              f"({v_max[i]} rad/s); the robot's limit is used", stacklevel=2)
                v = v_max[i]
            v_max[i] = v
        v_max = v_max / cfg.solver.steps_per_frame  # per frame: each of the steps integrates the frame time
        self.v_max = v_max
        constraints: list[Any] = [JointLimits(robot, q_min=q_min, q_max=q_max, v_max=v_max, gain=cfg.joint_limit_gain)]
        # Links with floor points in the sphere set (mesh feet): the points replace their spheres in
        # the floor constraint and the sanity checks.
        link_points = model.floor_points() if cfg.floor.link_points and robot.has_collision_data else {}
        self.floor_point_links: tuple[str, ...] = tuple(link_points)
        # Other links with floor points (floor.constraint.body_points): likewise, a fixed number of rows per link.
        body_points = self.body_floor_points(link_points) if robot.has_collision_data else {}
        self.body_point_links: tuple[str, ...] = tuple(body_points)
        self.floor_sphere_idxs: np.ndarray | None = None  # None: every sphere
        self.floor_point_joints = np.zeros(0, dtype=np.int64)
        self.floor_points = np.zeros((0, 3))
        if link_points or body_points:
            owners = model.sphere_links()
            replaced = [model.link_joint_index(k) for k in (*link_points, *body_points)]
            self.floor_sphere_idxs = np.flatnonzero(~np.isin(owners, replaced))
        if link_points:
            self.floor_point_joints = np.concatenate([np.full(len(p), model.link_joint_index(k))
                                                      for k, p in link_points.items()])
            self.floor_points = np.concatenate(list(link_points.values()))
        # every floor point (feet and other links), for the sanity checks
        self.sanity_point_joints = np.concatenate([self.floor_point_joints, *(
            np.full(len(p), model.link_joint_index(k)) for k, p in body_points.items())]).astype(np.int64)
        self.sanity_points = np.concatenate([self.floor_points, *body_points.values()]).reshape(-1, 3)
        if self.floor:
            if not robot.has_collision_data:
                raise ValueError("the floor constraint needs a collision sphere set")
            if self.floor_sphere_idxs is None or len(self.floor_sphere_idxs):  # every link may have floor points
                constraints.append(FloorConstraint(robot, sphere_idxs=self.floor_sphere_idxs,
                                                   max_rows=cfg.floor.max_rows, gain=cfg.floor.gain,
                                                   margin=cfg.floor.margin))
            if link_points:
                from extreme_motion_retargeting.tasks.locomotion.constraints import PointFloorConstraint

                constraints.append(PointFloorConstraint(robot, self.floor_point_joints, self.floor_points,
                                                        max_rows=cfg.floor.point_max_rows, gain=cfg.floor.gain,
                                                        margin=cfg.floor.margin))
            if body_points:
                from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPointFloorConstraint

                constraints.append(LinkPointFloorConstraint(
                    robot, [model.link_joint_index(k) for k in body_points], list(body_points.values()),
                    rows_per_link=cfg.floor.body_rows_per_link, gain=cfg.floor.gain, margin=cfg.floor.margin))
        if self.self_collision:
            if not robot.has_sc_data:
                raise ValueError("self-collision avoidance (on by default) needs a sphere set and self-collision pairs; "
                                 "self_collision=False turns it off")
            sc = cfg.self_collision
            if sc.selection == "capsules":
                caps = self.capsule_self_collision()
                constraints.append(caps)
                self.sc_caps = caps
                # per-pair margin (min(margin, d0) under zero_pose_clearance, whose zero-pose overlap is min(d0, 0))
                pair_margin = caps.offset - caps.radius[caps.pairs[:, 0]] - caps.radius[caps.pairs[:, 1]]
                self.sc_caps_shift = (pair_margin - np.minimum(pair_margin, 0.0) if sc.zero_pose_clearance
                                      else pair_margin)
            elif sc.selection == "links":
                from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

                margin: Any = sc.margin
                if sc.zero_pose_clearance:
                    d0 = model.zero_pose_sc_distances()  # frax's self_collision_distances at the default pose
                    margin = np.minimum(sc.margin, d0)
                    self.sc_offset = np.minimum(d0, 0.0)
                constraints.append(LinkPairSelfCollision(robot, max_rows=sc.max_rows, gain=sc.gain, margin=margin,
                                                         penalty=sc.penalty, pairs_per_link=sc.pairs_per_link,
                                                         multi_links=sc.multi_links))
            else:
                constraints.append(SelfCollisionConstraint(robot, max_rows=sc.max_rows, gain=sc.gain,
                                                           margin=sc.margin))
        regularization = np.full(robot.nv, cfg.damping)
        for joints, value in cfg.damping_groups.values():
            regularization[[model.joint_index(j) for j in joints]] = value
        tasks: list[Any] = [task]
        cl = cfg.contact_lock
        # the stance task: no-slip rows (no_slip_weight) and / or plant rows (plant_weight); either alone builds it
        self.no_slip = bool(cl.enabled and (cl.no_slip_weight > 0 or cl.plant_weight > 0))
        foot_points = model.floor_points() if self.no_slip else {}
        if self.no_slip and not foot_points:
            warnings.warn(f"{cfg.name}: the sphere set {model.spheres!r} has no floor points; the no-slip task is "
                          "left out", stacklevel=2)
            self.no_slip = False
        if self.no_slip:
            from extreme_motion_retargeting.tasks.locomotion.constraints import NoSlipTask

            feet = list(foot_points)
            if len(feet) != len(cl.ankles):
                raise ValueError(f"{cfg.name}: no_slip needs floor points on one robot foot per human foot "
                                 f"{list(cl.ankles)}; floor-point links {feet}")
            sole = [foot_points[f][farthest_points(foot_points[f], cl.no_slip_points)] for f in feet]
            tasks.append(NoSlipTask(
                robot,
                np.concatenate([np.full(len(p), model.link_joint_index(f)) for f, p in zip(feet, sole, strict=True)]),
                np.concatenate(sole), np.concatenate([np.full(len(p), i) for i, p in enumerate(sole)]),
                weight=cl.no_slip_weight, sigma=cl.no_slip_sigma, plant_weight=cl.plant_weight,
                plant_gain=cfg.gain if cl.plant_gain is None else cl.plant_gain,
                plant_margin=cfg.floor.margin if cl.plant_margin is None else cl.plant_margin,
                plant_sigma=cl.plant_sigma))
        kwargs = {"converge_max_iters": cfg.solver.converge_max_iters, "converge_tol": cfg.solver.converge_tol}
        so = cfg.solver
        # SCA-local smoothing acts on the capsule self-collision pairs: none without them (self-collision off or
        # another selection), so it is then left out
        use_sca = so.sca_smooth_weight > 0 and self.sc_caps is not None
        use_cap = so.cap_smooth_weight > 0 or so.cap_smooth_root_weight > 0
        if so.root_smooth_weight > 0 or use_sca or use_cap:
            # velocity reference terms: root_smooth_weight on the root translation (frax's v[:3], world frame; its
            # reference: see SolverSpec.root_smooth_weight), sca_smooth_* on the joints of nearly touching capsule pairs,
            # cap_smooth_* on the joints near their speed cap, their chains and the root translation
            from extreme_motion_retargeting.tasks.locomotion.constraints import AccelSmoothRetargeter, AccelSmoothSolver

            self.solver = AccelSmoothSolver(robot, tasks, constraints, regularization=regularization,
                                            solver_tol=so.solver_tol,
                                            accel_weight=np.where(np.arange(robot.nv) < 3, so.root_smooth_weight, 0.0))
            sca = None
            if use_sca:
                caps = self.sc_caps
                owners = np.asarray(caps.joint_idx)[np.asarray(caps.pairs)]  # [P, 2] frax joint of each capsule
                vm = np.asarray(robot.velocity_mask, dtype=bool)  # [joint, v]: the coordinates that move each joint
                mask = (vm[owners[:, 0]] | vm[owners[:, 1]]).astype(np.float64)
                mask[:, :robot.nv_floating] = 0.0  # actuated joints only
                sca = {"caps": caps, "pair_mask": mask, "weight": so.sca_smooth_weight, "near": so.sca_smooth_near,
                       "decay": so.sca_smooth_decay}
            vcap = None
            if use_cap:
                nf = robot.nv_floating
                vm = np.asarray(robot.velocity_mask, dtype=bool)  # [joint, v]; joint i moves coordinate i
                chain = (vm | vm.T).astype(np.float64)  # coordinate i: its ancestors and descendants
                chain[:nf, :] = 0.0
                chain[:, :nf] = 0.0
                vcap = {"v_max": np.concatenate([np.full(nf, np.inf), v_max]), "chain": chain,
                        "weight": so.cap_smooth_weight, "root_weight": so.cap_smooth_root_weight,
                        "near": so.cap_smooth_near, "decay": so.cap_smooth_decay}
            self.retargeter = AccelSmoothRetargeter(self.solver, preprocess, initial_q,
                                                    steps=cfg.solver.steps_per_frame, sca=sca, vcap=vcap, **kwargs)
        else:
            self.solver = DiffIKSolver(robot, tasks, constraints, regularization=regularization,
                                       solver_tol=cfg.solver.solver_tol)
            if cfg.solver.steps_per_frame > 1:
                from extreme_motion_retargeting.tasks.locomotion.constraints import MultiStepRetargeter

                self.retargeter = MultiStepRetargeter(self.solver, preprocess, initial_q,
                                                      steps=cfg.solver.steps_per_frame, **kwargs)
            else:
                self.retargeter = Retargeter(self.solver, preprocess, initial_q, **kwargs)
        self.preprocess = preprocess

    def capsule_self_collision(self) -> Any:
        """The self-collision CBF on the capsules of ``self_collision.capsules`` (selection ``"capsules"``): every
        capsule pair of the sphere set's self-collision link pairs plus ``extra_pairs``, without the YAML's
        ``exclude_pairs`` (pairs whose geometry cannot collide but whose capsules can); with
        ``zero_pose_clearance`` each pair keeps ``min(margin, d0)``, ``d0`` its distance at the default pose."""
        import yaml

        from extreme_motion_retargeting.robots.humanoid import resolve_sphere_source
        from extreme_motion_retargeting.tasks.locomotion.constraints import CapsuleSelfCollision

        sc, model = self.config.self_collision, self.model
        data = yaml.safe_load(resolve_sphere_source(sc.capsules).read_text(encoding="utf-8"))
        caps = data["capsules"]
        exclude = {tuple(sorted(p)) for p in data.get("exclude_pairs") or ()}
        owner, p0, p1, radius = [], [], [], []
        index: dict[str, list[int]] = {}
        for link, cs in caps.items():
            for c in cs:
                index.setdefault(link, []).append(len(owner))
                owner.append(model.link_joint_index(link))
                p0.append(c["p0"])
                p1.append(c["p1"])
                radius.append(c["radius"])
        link_pairs = {tuple(sorted(p)) for p in (*model.config.pairs_for(model.spheres), *sc.extra_pairs)} - exclude
        missing = sorted({k for p in link_pairs for k in p if k not in index})
        if missing:
            raise ValueError(f"{self.config.name}: no capsules for {missing} in {sc.capsules}")
        pairs = [(i, j) for a, b in sorted(link_pairs) for i in index[a] for j in index[b]]
        args = (model.robot, owner, p0, p1, radius, pairs)
        kwargs = {"max_rows": sc.max_rows, "gain": sc.gain, "penalty": sc.penalty}
        margin: Any = sc.margin
        if sc.zero_pose_clearance:
            zero = CapsuleSelfCollision(*args, **kwargs, margin=0.0)
            q0 = jnp.asarray(model.robot.default_configuration)
            d0 = np.asarray(zero.distances(model.robot.joint_to_world_transforms(q0))[0])
            margin = np.minimum(sc.margin, d0)
        return CapsuleSelfCollision(*args, **kwargs, margin=margin)

    def body_floor_points(self, exclude: Any = ()) -> dict[str, np.ndarray]:
        """Floor points of the links other than ``exclude`` (the feet) from ``floor.constraint.body_points``:
        ``{link: [P, 3]}`` in link frames (empty when it is off)."""
        fl = self.config.floor
        if fl.body_points is None:
            return {}
        import yaml

        from extreme_motion_retargeting.robots.humanoid import resolve_sphere_source

        text = resolve_sphere_source(fl.body_points).read_text(encoding="utf-8")
        data = yaml.safe_load(text).get("floor_points") or {}
        links = tuple(data)
        known = set(self.model.config.link_names)
        if any(k not in known for k in links):
            raise ValueError(f"{self.config.name}: body_points links {[k for k in links if k not in known]} are not "
                             f"links of {self.model.name}")
        return {k: np.asarray(data[k], dtype=np.float64).reshape(-1, 3) for k in links if k not in exclude}

    # ------------------------------------------------------------------ inputs
    def clip_params(self, motion: HumanMotion) -> ClipParams:
        """Uniform scale and floor drop of a motion (see the config docstring): ``leg_scale =
        upper_scale`` = robot (leg + upper) over human (leg + upper) chain length."""
        cfg = self.config
        human_leg, human_upper = (
            float(np.mean([chain_length([motion.rest_point(p) for p in c]) for c in spec.human]))
            for spec in (cfg.scaling.leg, cfg.scaling.upper))
        leg = upper = sum(self._robot_lengths) / (human_leg + human_upper)
        ankle = float(np.mean([motion.rest_height(a) for a in cfg.floor.human_ankles]))
        dz = leg * (ankle + motion.floor_z) - self.model.config.ankle_height
        return ClipParams(leg, upper, dz, human_leg, human_upper, ankle)

    def foot_contacts(self, motion: HumanMotion) -> np.ndarray:
        """Contact labels ``[T, F]`` of the human feet of ``contact_lock`` (see the config)."""
        cl = self.config.contact_lock
        ankle = motion.positions[:, motion.indices(cl.ankles)]
        toe = motion.positions[:, motion.indices(cl.toes)]
        out = np.zeros(ankle.shape[:2], dtype=bool)
        for pts in (ankle, toe):
            floor = np.percentile(pts[..., 2], cl.floor_percentile)
            vel = np.zeros(pts.shape[:2])
            if len(pts) > 1:
                d = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * motion.fps
                vel[1:-1] = 0.5 * (d[1:] + d[:-1])
                vel[0], vel[-1] = d[0], d[-1]
            out |= (pts[..., 2] < floor + cl.height_margin) & (vel < cl.speed_thresh)
        return out

    def contact_gate(self, motion: HumanMotion) -> np.ndarray | None:
        """Push-off speed gate ``[T, F]`` of the stance weights (``contact_lock.speed_fade`` > 0, default 0.3; None
        when it is 0): per human foot, 1 while its slower contact point (ankle or toe, among those within
        ``height_margin`` of their floor level) moves slower than ``speed_thresh - speed_fade``, falling (smoothstep)
        to 0 at ``speed_thresh``.
        :func:`contact_weights` applies it from each contact's slowest frame on, so a foot that starts to move inside
        its contact label (push-off) is let go as it speeds up, instead of being held to the label's end and making up
        the lag in one frame after it."""
        cl = self.config.contact_lock
        if cl.speed_fade <= 0:
            return None
        speed = np.full((motion.num_frames, len(cl.ankles)), np.inf)
        for names in (cl.ankles, cl.toes):
            pts = motion.positions[:, motion.indices(names)]
            floor = np.percentile(pts[..., 2], cl.floor_percentile)
            vel = np.zeros(pts.shape[:2])
            if len(pts) > 1:
                d = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * motion.fps
                vel[1:-1] = 0.5 * (d[1:] + d[:-1])
                vel[0], vel[-1] = d[0], d[-1]
            speed = np.minimum(speed, np.where(pts[..., 2] < floor + cl.height_margin, vel, np.inf))
        x = np.clip((cl.speed_thresh - speed) / cl.speed_fade, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def frames(self, motion: HumanMotion, params: ClipParams | None = None) -> dict[str, np.ndarray]:
        """Solver input of a motion: smoothed poses ``[T, m, 7]`` and params ``[T, 3]``."""
        poses = motion.poses(self.pose_joints, self.pose_rot_joints)
        if self.config.arm_frames.enabled:
            poses = self.with_arm_frames(motion, poses)
        cl = self.config.contact_lock
        contact = self.foot_contacts(motion) if cl.enabled else None
        gate = self.contact_gate(motion) if cl.enabled else None
        return self.frames_from_poses(poses, motion.fps, params if params is not None else self.clip_params(motion),
                                      contact=contact, contact_gate=gate)

    def lock_stance_targets(self, poses: np.ndarray, contact: np.ndarray) -> np.ndarray:
        """``poses`` with each human ankle's horizontal position held during its contacts (``contact_lock``
        ``target_lock_frames`` k, ``target_lock_settle`` m). The target is the human ankle plus an offset, continuous
        in position and velocity:

        - before a contact (k frames) the anchor's offset from the ankle at touch-down is faded in,
        - over the contact the target is the anchor (the contact's mean position), except
          that over its first and last m frames it still follows the ankle's motion since touch-down / up to lift-off,
          faded out / in, so its velocity runs smoothly to 0 and back,
        - after the contact (k frames) the anchor's offset from the ankle at lift-off is faded out.

        The fades are quintic smoothsteps; the offsets of neighbouring contacts add up. Only the small stance drift is
        ever added to the human ankle, so the target never runs ahead of a fast swing."""
        cl = self.config.contact_lock
        k, m = cl.target_lock_frames, cl.target_lock_settle
        out = poses.copy()
        T = len(poses)

        def ramp(n):
            x = np.arange(1, n + 1) / (n + 1)
            return x ** 3 * (10 - 15 * x + 6 * x ** 2)  # quintic smoothstep: no jump in acceleration

        r_k, r_m = ramp(k), ramp(m)
        for f, ankle in enumerate(cl.ankles):
            idx = [i for i, h in enumerate(self.pose_joints) if h == ankle]
            if not idx:
                continue
            xy = poses[:, idx[0], :2]
            offset = np.zeros((T, 2))
            for a, b in contact_intervals(contact[:, f], cl.min_frames):
                anchor = xy[a:b].mean(axis=0)
                s0, e = max(a - k, 0), min(b + k, T)
                offset[s0:a] += r_k[k - (a - s0):, None] * (anchor - xy[a])
                offset[b:e] += r_k[::-1][:e - b, None] * (anchor - xy[b - 1])
                follow_in = np.ones(b - a)  # 1 - fade of the motion since touch-down
                n = min(m, b - a)
                follow_in[:n] = 1.0 - r_m[:n]
                follow_in[n:] = 0.0
                follow_out = np.zeros(b - a)  # fade-in of the motion up to lift-off
                n = min(m, b - a)
                follow_out[b - a - n:] = 1.0 - r_m[:n][::-1]
                offset[a:b] += (anchor - xy[a:b]) + follow_in[:, None] * (xy[a:b] - xy[a]) \
                    + follow_out[:, None] * (xy[a:b] - xy[b - 1])
            for i in idx:
                out[:, i, :2] = poses[:, i, :2] + offset
        return out

    def root_targets(self, poses: np.ndarray, params: ClipParams) -> np.ndarray:
        """Root-frame FrameTask targets ``[T, 3]`` of poses ``[T, m, 7]`` (the root row of ``preprocess``'s
        ``frame_pos``, in numpy: per-clip calls of the JAX ``preprocess`` cost a dispatch per op)."""
        from scipy.spatial.transform import Rotation

        hip_idx, root, rot_offset, root_offset = self._root_target_spec
        poses = np.asarray(poses, dtype=np.float64)
        hips = poses[:, hip_idx, :3].mean(axis=1)
        rm = Rotation.from_quat(poses[:, root, 3:7], scalar_first=True).as_matrix() @ rot_offset
        tgt = params.leg_scale * hips + rm @ root_offset
        tgt[:, 2] -= params.floor_dz
        return tgt

    def with_arm_frames(self, motion: HumanMotion, poses: np.ndarray) -> np.ndarray:
        """``poses`` with the rotations of the frames tracking an ``arm_frames`` shoulder or elbow
        replaced by :func:`~extreme_motion_retargeting.tasks.locomotion.arms.bone_arm_rotations` (on the
        canonical arm direction of ``rest_calibration`` when it is enabled)."""
        from scipy.spatial.transform import Rotation

        from extreme_motion_retargeting.tasks.locomotion.arms import bone_arm_rotations

        af, rc = self.config.arm_frames, self.config.rest_calibration
        poses = np.array(poses, dtype=np.float64, copy=True)
        for chain in af.chains:
            reference = rc.bones[chain[0]][1] if rc.enabled and chain[0] in rc.bones else None
            upper, fore = bone_arm_rotations(motion.rotations, motion.positions, motion.indices(chain),
                                             af.forward, af.blend_deg, reference=reference)
            for name, rot in ((chain[0], upper), (chain[1], fore)):
                for k, rj in enumerate(self.pose_rot_joints):
                    if rj == name:
                        poses[:, k, 3:] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        return poses

    def frames_from_poses(self, poses: np.ndarray, fps: float, params: ClipParams,
                          contact: np.ndarray | None = None,
                          contact_gate: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Solver input from raw poses ``[T, m, 7]`` in :attr:`pose_joints` order (smoothed here);
        ``contact [T, F]`` (human foot contact labels) gives the no-slip task its weights, ``contact_gate [T, F]``
        (:meth:`contact_gate`, optional) scales them inside the contacts."""
        from frax.ik import smooth_poses

        cfg = self.config
        poses = np.asarray(poses, dtype=np.float64)
        if cfg.sigma_rot > 0 or cfg.sigma_pos > 0:
            poses = smooth_poses(poses, 1.0 / fps, sigma_pos=cfg.sigma_pos, sigma_rot=cfg.sigma_rot)
        cl = cfg.contact_lock
        if contact is not None and cl.target_lock_frames > 0:  # contact_lock.target_lock_frames
            poses = self.lock_stance_targets(poses, contact)
        out = {"poses": poses, "params": np.broadcast_to(params.vector(), (len(poses), 3)).copy()}
        if self.no_slip:  # the task's per-step contact weights (none in contact without labels)
            out["contact"] = (contact_weights(contact, cl.min_frames, cl.blend_frames, cl.ramp_in_frames, contact_gate)
                              if contact is not None
                              else np.zeros((len(poses), len(cl.ankles))))
        if cfg.solver.root_smooth_weight > 0:
            # root target velocity (m/s; frame t moves the root from the target of t-1 to t)
            tgt = self.root_targets(out["poses"], params)
            vel = np.zeros_like(tgt)
            vel[1:] = np.diff(tgt, axis=0) * fps
            out["root_vel"] = vel
        return out

    # ------------------------------------------------------------------ solve
    def offline(self, fps: float, devices: int = 1, bucket: int | None = None):
        """frax ``OfflineRetargeter`` on the first ``devices`` CPU devices (cached)."""
        from frax.ik import OfflineRetargeter

        bucket = int(bucket if bucket is not None else self.config.solver.bucket)
        avail = jax.devices("cpu")
        if devices > len(avail):
            raise ValueError(f"{devices} devices requested, JAX has {len(avail)} CPU devices; call "
                             "solvers.set_cpu_device_count before JAX initialises")
        key = (float(fps), int(devices), bucket)
        if key not in self._offline:
            self._offline[key] = OfflineRetargeter(self.retargeter, 1.0 / fps, bucket=bucket,
                                                   devices=avail[:devices])
        return self._offline[key]

    @staticmethod
    def _precompile(offline: Any, clips: Sequence[dict[str, np.ndarray]]) -> float:
        """Compile every batch shape ``offline(clips)`` will use (the grouping and padding of frax's
        ``OfflineRetargeter.__call__``), so that the solve can be timed without compilation (frax
        otherwise compiles later shapes while earlier batches run). Returns the compile seconds."""
        from frax.ik.retargeter import _pad_with_last_frame

        n = min(len(offline.devices), len(clips))
        lengths = [len(jax.tree.leaves(c)[0]) for c in clips]
        order = sorted(range(len(clips)), key=lambda i: -lengths[i])
        before = offline.compile_time
        for g in range(0, len(order), n):
            group = order[g:g + n]
            length = -(-lengths[group[0]] // offline.bucket) * offline.bucket
            members = [clips[i] for i in group] + [clips[group[0]]] * (n - len(group))
            batch = jax.tree.map(lambda *x: np.stack(x), *[_pad_with_last_frame(c, length) for c in members])
            leaves, structure = jax.tree.flatten(batch)
            key = (structure, tuple(x.shape for x in leaves))
            if key not in offline.compiled:
                start = time.perf_counter()
                offline.compiled[key] = offline.retarget.lower(batch).compile()
                offline.compile_time += time.perf_counter() - start
        return offline.compile_time - before

    def retarget_frames(self, clips: Sequence[dict[str, np.ndarray]], fps: float, devices: int = 1,
                        bucket: int | None = None) -> tuple[list[np.ndarray], dict[str, float]]:
        """Solve clips of solver input (same fps); returns ``q`` per clip and timing.

        Every shape is compiled first; ``solve_s`` is the wall time of the solve alone (padding to
        the bucket included), ``fps`` the clip frames over it.
        """
        clips = list(clips)
        offline = self.offline(fps, devices, bucket)
        compile_s = self._precompile(offline, clips)
        start = time.perf_counter()
        qs = offline(clips)
        solve = max(time.perf_counter() - start, 1e-12)
        frames = sum(len(c["poses"]) for c in clips)
        padded = sum(-(-len(c["poses"]) // offline.bucket) * offline.bucket for c in clips)
        return qs, {"compile_s": compile_s, "solve_s": solve, "frames": frames, "padded_frames": padded,
                    "fps": frames / solve, "devices": min(devices, len(clips))}

    def retarget(self, motion: HumanMotion, bucket: int | None = None) -> LocomotionResult:
        """Retarget one clip sequentially on one CPU device."""
        return self.retarget_many([motion], devices=1, bucket=bucket)[0]

    def retarget_many(self, motions: Sequence[HumanMotion], devices: int = 1,
                      bucket: int | None = None) -> list[LocomotionResult]:
        """Retarget clips, batched over ``devices`` CPU devices (clips grouped by frame rate).

        ``devices = 1`` solves the clips one after the other on one device. The timing of each
        result is the timing of its whole batch call (``batch_*`` keys; ``batch_index`` numbers the
        batches, one per frame rate).
        """
        results: list[LocomotionResult | None] = [None] * len(motions)
        by_fps: dict[float, list[int]] = {}
        for i, m in enumerate(motions):
            by_fps.setdefault(float(m.fps), []).append(i)
        for batch, (fps, idx) in enumerate(by_fps.items()):
            params = [self.clip_params(motions[i]) for i in idx]
            clips = [self.frames(motions[i], p) for i, p in zip(idx, params, strict=True)]
            qs, timing = self.retarget_frames(clips, fps, devices, bucket)
            timing["index"] = batch
            for i, p, q in zip(idx, params, qs, strict=True):
                results[i] = self._result(motions[i], q, p, timing)
        return results  # type: ignore[return-value]

    def smooth(self, result: LocomotionResult, window: int | None = None, order: int | None = None,
               envelope_sigma: float | None = None) -> LocomotionResult:
        """A smoothed copy of a solved result (optional output filter, off by default; see
        :mod:`extreme_motion_retargeting.tasks.locomotion.postfilter`): a Savitzky-Golay filter of ``window``
        frames on the joints and the root, joints clipped to the config's limits, the solved frames kept where
        the filter would bring two links closer than they are allowed to be (the self-collision geometry of
        :meth:`sanity`) or move a joint faster than the solve's speed limit, and a smooth root lift that keeps
        the robot's lowest floor point (the geometry of the floor constraint) no lower than in ``result``. The
        lift is left out without the floor constraint.
        ``result`` is not changed; the copy records the filter and its statistics in ``meta["post_filter"]``
        and its time in ``timing["post_filter_s"]``."""
        from extreme_motion_retargeting.tasks.locomotion import postfilter

        t0 = time.perf_counter()
        robot = self.model.robot
        with_lift = self.floor and robot.has_collision_data
        lowest = (lambda q: self._sanity_per_frame(q, only="lowest")["lowest"]) if with_lift else None
        with_self = self.sc_caps is not None or robot.has_sc_data
        self_distance = (lambda q: self._sanity_per_frame(q, only="self_dist")["self_dist"]) if with_self else None
        q, stats = postfilter.smooth_trajectory(
            result.q, self.q_min, self.q_max, lowest, self_distance,
            max_step=self.v_max * self.config.solver.steps_per_frame / result.fps,  # v_max is per solver step
            window=postfilter.DEFAULT_WINDOW if window is None else window,
            order=postfilter.DEFAULT_ORDER if order is None else order,
            envelope_sigma=postfilter.DEFAULT_ENVELOPE_SIGMA if envelope_sigma is None else envelope_sigma)
        return LocomotionResult(
            robot=result.robot, fps=result.fps, q=q, joint_names=list(result.joint_names), root_link=result.root_link,
            timing={**result.timing, "post_filter_s": time.perf_counter() - t0},
            meta={**result.meta, "post_filter": {"type": "savgol", **stats}})

    def sanity(self, q: np.ndarray, floor_tol: float = 1e-3) -> dict[str, float]:
        """Quick checks of a trajectory with the robot's own model (not the evaluation metrics):
        non-finite values, joint-limit violation (rad, robot limits and the config's limits), root
        height, the lowest collision sphere bottom (m, < 0 is below the floor; the floor points instead
        of the spheres of links that have them) and the share of frames with a sphere more than
        ``floor_tol`` below it, foot end-effector heights, and the
        closest self-collision pair distance when the model has self-collision pairs."""
        robot = self.model.robot
        q = np.asarray(q, dtype=np.float64)
        out: dict[str, float] = {"frames": float(len(q)), "nonfinite": float(np.count_nonzero(~np.isfinite(q)))}
        joints = q[:, robot.nq_floating:]
        lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
        out["limit_violation_robot"] = float(max(0.0, (lo - joints).max(), (joints - hi).max()))
        out["limit_violation_config"] = float(max(0.0, (self.q_min - joints).max(), (joints - self.q_max).max()))
        out["root_z_min"], out["root_z_median"], out["root_z_max"] = (float(x) for x in
                                                                     np.percentile(q[:, 2], [0, 50, 100]))
        per_frame = self._sanity_per_frame(q)
        low = per_frame["feet"].min(axis=1)
        out["foot_ee_z_min"], out["foot_ee_z_p5"], out["foot_ee_z_median"] = (float(x) for x in
                                                                             np.percentile(low, [0, 5, 50]))
        if "bottom" in per_frame:
            bottom = per_frame["bottom"]
            out["sphere_bottom_min"] = float(bottom.min())
            out["frames_below_floor"] = float(np.mean(bottom < -floor_tol))
        if "self_dist" in per_frame:
            d = per_frame["self_dist"]
            out["self_collision_min_dist"] = float(d.min())
            out["frames_self_collision"] = float(np.mean(d < -1e-9))  # 1 nm: round-off at the zero pose
        return out

    SANITY_CHUNK = 1024

    def _sanity_per_frame(self, q: np.ndarray, only: str | None = None) -> dict[str, np.ndarray]:
        """Per-frame quantities of :meth:`sanity`: the two foot end-effector heights ``[T, 2]``, the
        lowest sphere bottom / floor point ``[T]`` and the closest self-collision distance ``[T]``.
        ``only`` computes one quantity alone, with its own kernel: ``"self_dist"``, or ``"lowest"``
        (the lowest sphere bottom / floor point again, :meth:`_lowest_frame`).

        One compiled kernel over fixed blocks of :attr:`SANITY_CHUNK` frames per CPU device (the last
        block padded by repeating its final frame), so clips of any length share a single compilation;
        with several JAX devices the blocks are split across them (``jax.pmap``). The exact
        self-collision distance (every sphere pair) dominates the cost."""
        nd = jax.local_device_count()
        kernels = self.__dict__.setdefault("_sanity_kernels", {})
        if only not in kernels:
            frame_fn = jax.vmap({None: self._sanity_frame, "lowest": self._lowest_frame,
                                 "self_dist": lambda x: {"self_dist": self._sanity_frame(x)["self_dist"]}}[only])
            kernels[only] = jax.pmap(frame_fn) if nd > 1 else jax.jit(frame_fn)
        kernel = kernels[only]
        t, c = len(q), self.SANITY_CHUNK
        block = c * nd
        parts: list[dict[str, np.ndarray]] = []
        for s in range(0, t, block):
            chunk = q[s:s + block]
            n = len(chunk)
            if n < block:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], block - n, axis=0)])
            if nd > 1:
                chunk = chunk.reshape(nd, c, -1)
            res = kernel(jnp.asarray(chunk))
            parts.append({k: np.asarray(v).reshape(block, *np.shape(v)[2 if nd > 1 else 1:])[:n]
                          for k, v in res.items()})
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _sanity_frame(self, q: jax.Array) -> dict[str, jax.Array]:
        robot = self.model.robot
        out = {"feet": jnp.stack([robot.left_foot_transform(q)[2, 3], robot.right_foot_transform(q)[2, 3]])}
        if robot.has_collision_data:
            pos = robot.link_collision_positions(q)
            bottom = pos[..., 2] - jnp.asarray(robot.flat_collision_radii)
            if self.floor_sphere_idxs is not None:  # mesh feet (other links): their floor points, not their spheres
                bottom = bottom[self.floor_sphere_idxs]
                tfs = robot.joint_to_world_transforms(q)[self.sanity_point_joints]
                pts_z = jnp.einsum("kb,kb->k", tfs[:, 2, :3], jnp.asarray(self.sanity_points)) + tfs[:, 2, 3]
                bottom = jnp.concatenate([bottom, pts_z])
            out["bottom"] = bottom.min()
        if self.sc_caps is not None:
            h = self.sc_caps.distances(robot.joint_to_world_transforms(q))[0]
            out["self_dist"] = (h + jnp.asarray(self.sc_caps_shift)).min()
        elif robot.has_sc_data:
            d = robot.self_collision_distances(q)
            out["self_dist"] = (d if self.sc_offset is None else d - jnp.asarray(self.sc_offset)).min()
        return out

    def _lowest_frame(self, q: jax.Array) -> dict[str, jax.Array]:
        """The ``bottom`` of :meth:`_sanity_frame` alone, about twice as fast on robots with many floor points:
        each point takes the height row of its link's transform instead of the whole transform."""
        robot = self.model.robot
        bottom = robot.link_collision_positions(q)[..., 2] - jnp.asarray(robot.flat_collision_radii)
        if self.floor_sphere_idxs is None:
            return {"lowest": bottom.min()}
        rows = robot.joint_to_world_transforms(q)[:, 2, :][self.sanity_point_joints]  # [K, 4]
        pts_z = jnp.einsum("kb,kb->k", rows[:, :3], jnp.asarray(self.sanity_points)) + rows[:, 3]
        return {"lowest": jnp.concatenate([bottom[self.floor_sphere_idxs], pts_z]).min()}

    def _result(self, motion: HumanMotion, q: np.ndarray, params: ClipParams,
                timing: dict[str, float]) -> LocomotionResult:
        meta = {
            "human_model": motion.human_model, "human_meta": dict(motion.meta), "config": self.config.path,
            "robot_config": self.model.config.path, "spheres": self.model.spheres,
            "self_collision": self.self_collision, "floor_constraint": self.floor, "clip_params": params.to_dict(),
        }
        if self.floor_point_links:
            meta["floor_point_links"] = list(self.floor_point_links)
        if self.body_point_links:
            meta["floor_body_point_links"] = list(self.body_point_links)
        return LocomotionResult(
            robot=self.model.name, fps=float(motion.fps), q=np.asarray(q, dtype=np.float64),
            joint_names=list(self.model.joint_names), root_link=self.model.config.root_link,
            timing={f"batch_{k}": float(v) for k, v in timing.items()}, meta=meta)


__all__ = ["ClipParams", "LocomotionRetargeter", "chain_length"]
