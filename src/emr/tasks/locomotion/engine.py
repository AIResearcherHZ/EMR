"""Config-driven whole-body retargeting on frax differential IK.

:class:`LocomotionRetargeter` turns a :class:`~emr.tasks.locomotion.config.LocomotionConfig`
and a :class:`~emr.robots.humanoid.HumanoidModel` into frax objects, the same
structure as frax's ``examples/ik/lafan1/lafan1_g1.py``:

* a :class:`frax.ik.FrameTask` over the tracked links (one gain, per-link position / rotation
  weights), fed by a ``preprocess`` that scales the human joint poses to the robot;
* :class:`frax.ik.JointLimits` (with per-joint overrides), :class:`frax.ik.FloorConstraint` on the
  robot's collision spheres and, for feet with floor points, a
  :class:`~emr.tasks.locomotion.constraints.PointFloorConstraint` on those
  points; when switched on, self-collision avoidance (one row per link pair,
  :class:`~emr.tasks.locomotion.constraints.LinkPairSelfCollision`, or frax's
  :class:`frax.ik.SelfCollisionConstraint` on sphere pairs);
* the no-slip stance task (:class:`~emr.tasks.locomotion.constraints.NoSlipTask`)
  when the config's ``contact_lock`` enables it;
* a :class:`frax.ik.DiffIKSolver` with per-joint velocity damping, wrapped in a
  :class:`frax.ik.Retargeter` (converges on the first frame, then ``steps_per_frame`` IK steps per
  frame in a ``lax.scan``), run by :class:`frax.ik.OfflineRetargeter` on one or more CPU devices.

Per clip the frames are a pytree ``{"poses": [T, m, 7], "params": [T, 3]}``: the human poses
(position, wxyz quaternion) of the tracked joints (plus the hip-center joints when they are not
tracked) and the clip's ``(leg_scale, upper_scale, floor_dz)``, repeated per frame. The scales live
in the data rather than in the compiled function, so clips of different subjects share one
compilation and one batch.

On one device, when the floor rows are all floor points and self-collision uses capsules (the
registered configs), :meth:`LocomotionRetargeter.retarget_frames` skips frax's retargeter and solves
every clip in one packed ``lax.scan`` over blocks of :attr:`LocomotionRetargeter.TAPE_BLOCK` frames
(the clips back to back, each started from its own converged first frame): the same tasks and
constraints as a lean QP per IK step, with one compilation for any set of clips.
"""

from __future__ import annotations

import gc
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emr.solvers.jax_setup import CompiledCache, configure_jax_env, enable_x64, trim_heap

configure_jax_env()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from emr.human.body import HumanMotion  # noqa: E402
from emr.robots.humanoid import HumanoidConfig, HumanoidModel, farthest_points, load_humanoid  # noqa: E402
from emr.tasks.locomotion.config import LocomotionConfig, load_locomotion_config  # noqa: E402
from emr.tasks.locomotion.result import LocomotionResult  # noqa: E402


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
    edges = np.flatnonzero(np.diff(np.concatenate([[False], np.asarray(mask, dtype=bool), [False]]).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= min_frames]


def contact_weights(
    contact: np.ndarray,
    min_frames: int = 3,
    blend_frames: int = 3,
    ramp_in_frames: int = 0,
    gate: np.ndarray | None = None,
) -> np.ndarray:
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
    r = max(ramp_in_frames, 0)
    down = 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / (k + 1))
    up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 1) / (r + 1))
    for f in range(contact.shape[1]):
        for a, b in contact_intervals(contact[:, f], min_frames):
            inside = np.ones(b - a)
            n = min(r, b - a)
            e = min(b + k, t)
            inside[:n] = up[:n]
            if gate is None:
                w = np.concatenate([inside, down])
            else:
                g = np.array(gate[a:b, f], dtype=np.float64)
                g[: int(np.argmax(g))] = 1.0  # the landing side (before the slowest frame) keeps its weight
                inside = inside * g
                w = np.concatenate([inside, inside[-1] * down])
            out[a:e, f] = np.maximum(out[a:e, f], w[: e - a])
    return out


def chain_length(points: Sequence[np.ndarray]) -> float:
    """Length of the polyline through ``points``."""
    return float(np.linalg.norm(np.diff(np.stack(points), axis=0), axis=1).sum())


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

    SANITY_CHUNK = 64
    TAPE_BLOCK = 256
    INIT_CHUNK = 8

    def __init__(
        self,
        robot: str | HumanoidModel = "unitree_g1",
        config: LocomotionConfig | str | Path | None = None,
        human_model: str = "soma",
        self_collision: bool = True,
        spheres: str | None = None,
        floor: bool | None = None,
    ) -> None:
        configure_jax_env()
        enable_x64()
        if config is None:
            config = load_locomotion_config(
                human_model, robot.name if isinstance(robot, HumanoidModel) else HumanoidConfig.load(robot).name
            )
        elif not isinstance(config, LocomotionConfig):
            config = load_locomotion_config(config)
        extra = config.self_collision.extra_pairs if self_collision else ()
        if isinstance(robot, HumanoidModel):
            have = {tuple(sorted(p)) for p in robot.config.pairs_for(robot.spheres)}
            # A built model without the config's extra pairs is rebuilt from its config and sphere set (no
            # collision model: the check in _build raises).
            self.model = (
                load_humanoid(robot.config, robot.spheres, extra_pairs=extra)
                if (robot.spheres is not None and any(tuple(sorted(p)) not in have for p in extra))
                else robot
            )
        else:
            self.model = load_humanoid(robot, spheres, extra_pairs=extra)
        self.config = config
        self.self_collision = bool(self_collision)
        self.floor = config.floor.constraint if floor is None else bool(floor)
        self._offline = {}
        self._packed_compiled: CompiledCache = CompiledCache(4)
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self) -> None:
        from frax.ik import DiffIKSolver, FloorConstraint, FrameTask, JointLimits, Retargeter, SelfCollisionConstraint
        from frax.utils.rotation_utils import quat_wxyz_to_rmat, rmat_to_quat_wxyz

        from emr.tasks.locomotion.constraints import (
            AccelSmoothRetargeter,
            AccelSmoothSolver,
            LinkPairSelfCollision,
            LinkPointFloorConstraint,
            MultiStepRetargeter,
            PointFloorConstraint,
            build_noslip_task,
            resolve_humanoid_limits_and_damping,
        )

        cfg = self.config
        model = self.model
        robot = model.robot
        frames = cfg.frames
        n = len(cfg.frames)
        root = cfg.root_frame
        if frames[root].robot != model.config.root_link:
            raise ValueError(
                f"the 'root' frame tracks {frames[root].robot}, not the root link {model.config.root_link}"
            )
        # Human joints of the pose array: the tracked frames, then hip-center joints not tracked.
        pos_names = [f.human for f in frames]
        rot_names = [f.rot_joint for f in frames]
        aux = [h for h in cfg.scaling.hip_center if h not in pos_names]
        self.pose_joints = tuple(pos_names + aux)
        self.pose_rot_joints = tuple(rot_names + aux)
        hip_idx = np.array([self.pose_joints.index(h) for h in cfg.scaling.hip_center])
        leg_rows = np.array([i for i, f in enumerate(frames) if f.position == "leg"], dtype=int)
        root_rows = [i for i, f in enumerate(frames) if f.position == "root"]
        rot_offsets = np.stack([f.rot_offset_matrix() for f in frames])
        tfs0 = model.zero_pose_transforms()
        root_tf = tfs0[model.link_joint_index(model.config.root_link)]
        self.root_offset = root_offset = root_tf[:3, :3].T @ (
            root_tf[:3, 3] - model.link_position(cfg.scaling.robot_hip_center, tfs0)
        )
        self._root_target_spec = (hip_idx, root, rot_offsets[root], root_offset)
        self._robot_lengths = tuple(
            float(np.mean([chain_length([model.link_position(p, tfs0) for p in c]) for c in spec.robot]))
            for spec in (cfg.scaling.leg, cfg.scaling.upper)
        )

        def preprocess(frame: dict[str, jax.Array]) -> dict[str, jax.Array]:
            poses, (leg, upper, dz) = frame["poses"], frame["params"]
            pos = poses[:n, :3]
            rmats = jax.vmap(quat_wxyz_to_rmat)(poses[:n, 3:]) @ rot_offsets
            hips = jnp.mean(poses[hip_idx, :3], axis=0)
            targets = leg * hips + upper * (pos - hips)
            for i in root_rows:
                targets = targets.at[i].set(leg * hips + rmats[i] @ root_offset)
            if len(leg_rows):
                targets = targets.at[leg_rows].set(leg * pos[leg_rows])
            return {
                "frame_pos": targets.at[:, 2].add(-dz),
                "frame_rmat": rmats,
                **{k: frame[k] for k in ("contact", "root_vel") if k in frame},
            }

        def initial_q(frame: dict[str, jax.Array]) -> jax.Array:
            ref = preprocess(frame)
            return (
                jnp.asarray(robot.default_configuration)
                .at[:3]
                .set(ref["frame_pos"][root])
                .at[3:7]
                .set(rmat_to_quat_wxyz(ref["frame_rmat"][root]))
            )

        self._frame_joints = np.array([model.link_joint_index(f.robot) for f in frames], dtype=np.int64)
        self._w_pos = np.array([f.pos_weight for f in frames], dtype=np.float64)
        self._w_rot = np.array([f.rot_weight for f in frames], dtype=np.float64)
        q_min, q_max, v_max_raw, reg = resolve_humanoid_limits_and_damping(model, cfg, warn_limits=True)
        self.q_min = q_min
        self.q_max = q_max
        self.v_max = v_max_raw / cfg.solver.steps_per_frame  # per IK step: each of the steps integrates the frame time
        self._reg_diag = reg
        self.sc_offset = None  # zero-pose overlap of each sphere pair (zero_pose_clearance)
        # selection "capsules": the sanity check measures the capsules (the geometry the CBF holds apart), as
        # h + sc_caps_shift = distance - radii - zero-pose overlap of each capsule pair
        self.sc_caps = None
        self.sc_caps_shift = 0.0
        self._sc_correction = None  # the self-collision correction steps (SelfCollisionSpec.correction_steps)
        constraints: list[Any] = [
            JointLimits(robot, q_min=q_min, q_max=q_max, v_max=self.v_max, gain=cfg.joint_limit_gain)
        ]

        # Links with floor points in the sphere set (mesh feet): the points replace their spheres in
        # the floor constraint and the sanity checks.
        link_points = model.floor_points() if cfg.floor.link_points and robot.has_collision_data else {}
        # Other links with floor points (floor.constraint.body_points): likewise, a fixed number of rows per link.
        body_points = self.body_floor_points(link_points) if robot.has_collision_data else {}
        self.floor_point_links = tuple(link_points)
        self.body_point_links = tuple(body_points)
        self._link_points_dict = link_points
        self.floor_sphere_idxs = (
            np.flatnonzero(
                ~np.isin(model.sphere_links(), [model.link_joint_index(k) for k in (*link_points, *body_points)])
            )
            if (link_points or body_points)
            else None
        )
        self.floor_point_joints = (
            np.concatenate([np.full(len(p), model.link_joint_index(k)) for k, p in link_points.items()])
            if link_points
            else np.zeros(0, dtype=np.int64)
        )
        self.floor_points = np.concatenate(list(link_points.values())) if link_points else np.zeros((0, 3))
        # every floor point (feet and other links), for the sanity checks
        self.sanity_point_joints = np.concatenate(
            [self.floor_point_joints, *(np.full(len(p), model.link_joint_index(k)) for k, p in body_points.items())]
        ).astype(np.int64)
        self.sanity_points = np.concatenate([self.floor_points, *body_points.values()]).reshape(-1, 3)

        by_j: dict[int, list[np.ndarray]] = {}
        for k_link, pts_l in (*link_points.items(), *body_points.items()):
            by_j.setdefault(model.link_joint_index(k_link), []).append(
                np.asarray(pts_l, dtype=np.float64).reshape(-1, 3)
            )
        if by_j:
            u_j = sorted(by_j)
            cat = [np.concatenate(by_j[j], axis=0) for j in u_j]
            pmax = max(len(p) for p in cat)
            pad_pts = np.zeros((len(u_j), pmax, 3))
            pad_val = np.zeros((len(u_j), pmax), dtype=bool)
            for idx_u, p in enumerate(cat):
                pad_pts[idx_u, : len(p)], pad_val[idx_u, : len(p)] = p, True
            self._sanity_u_joints = np.asarray(u_j, dtype=np.int64)
            self._sanity_padded_pts = pad_pts
            self._sanity_valid = pad_val
        else:
            self._sanity_u_joints = np.zeros(0, dtype=np.int64)
            self._sanity_padded_pts = np.zeros((0, 0, 3))
            self._sanity_valid = np.zeros((0, 0), dtype=bool)

        self._body_floor_con: LinkPointFloorConstraint | None = None
        if self.floor:
            if not robot.has_collision_data:
                raise ValueError("the floor constraint needs a collision sphere set")
            if self.floor_sphere_idxs is None or len(self.floor_sphere_idxs):  # every link may have floor points
                constraints.append(
                    FloorConstraint(
                        robot,
                        sphere_idxs=self.floor_sphere_idxs,
                        max_rows=cfg.floor.max_rows,
                        gain=cfg.floor.gain,
                        margin=cfg.floor.margin,
                    )
                )
            if link_points:
                constraints.append(
                    PointFloorConstraint(
                        robot,
                        self.floor_point_joints,
                        self.floor_points,
                        max_rows=cfg.floor.point_max_rows,
                        gain=cfg.floor.gain,
                        margin=cfg.floor.margin,
                    )
                )
            if body_points:
                self._body_floor_con = LinkPointFloorConstraint(
                    robot,
                    [model.link_joint_index(k) for k in body_points],
                    list(body_points.values()),
                    rows_per_link=cfg.floor.body_rows_per_link,
                    gain=cfg.floor.gain,
                    margin=cfg.floor.margin,
                )
                constraints.append(self._body_floor_con)
        if self.self_collision:
            if not robot.has_sc_data:
                raise ValueError(
                    "self-collision avoidance (on by default) needs a sphere set and self-collision pairs; "
                    "self_collision=False turns it off"
                )
            sc = cfg.self_collision
            if sc.selection == "capsules":
                self.sc_caps = caps = self.capsule_self_collision()
                constraints.append(caps)
                # per-pair margin (min(margin, d0) under zero_pose_clearance, whose zero-pose overlap is min(d0, 0))
                pm = caps.offset - caps.radius[caps.pairs[:, 0]] - caps.radius[caps.pairs[:, 1]]
                self.sc_caps_shift = pm - np.minimum(pm, 0.0) if sc.zero_pose_clearance else pm
                if sc.correction_steps > 0:
                    self._sc_correction = {
                        "caps": caps,
                        "frame_joints": self._frame_joints,
                        "steps": int(sc.correction_steps),
                        "tol": float(sc.correction_tol),
                        "dt": 1.0 / float(sc.gain),
                    }
            elif sc.selection == "links":
                # frax's self_collision_distances at the default pose
                d0 = model.zero_pose_sc_distances() if sc.zero_pose_clearance else None
                self.sc_offset = None if d0 is None else np.minimum(d0, 0.0)
                constraints.append(
                    LinkPairSelfCollision(
                        robot,
                        max_rows=sc.max_rows,
                        gain=sc.gain,
                        margin=sc.margin if d0 is None else np.minimum(sc.margin, d0),
                        penalty=sc.penalty,
                        pairs_per_link=sc.pairs_per_link,
                        multi_links=sc.multi_links,
                    )
                )
            else:
                constraints.append(SelfCollisionConstraint(robot, max_rows=sc.max_rows, gain=sc.gain, margin=sc.margin))

        tasks: list[Any] = [
            FrameTask(
                robot,
                list(self._frame_joints),
                gain_pos=cfg.gain,
                gain_rot=cfg.gain,
                weight_pos=self._w_pos,
                weight_rot=self._w_rot,
            )
        ]
        cl = cfg.contact_lock
        # the stance task: no-slip rows (no_slip_weight) and / or plant rows (plant_weight); either alone builds it
        self.no_slip = bool(cl.enabled and (cl.no_slip_weight > 0 or cl.plant_weight > 0))
        self._noslip_task = None
        foot_points = model.floor_points() if self.no_slip else {}
        if self.no_slip and not foot_points:
            warnings.warn(
                f"{cfg.name}: the sphere set {model.spheres!r} has no floor points; the no-slip task is left out",
                stacklevel=2,
            )
            self.no_slip = False
        if self.no_slip:
            if len(foot_points) != len(cl.ankles):
                raise ValueError(
                    f"{cfg.name}: no_slip needs floor points on one robot foot per human foot {list(cl.ankles)}; "
                    f"floor-point links {list(foot_points)}"
                )
            self._noslip_task = build_noslip_task(model, foot_points, cl, cfg.gain, cfg.floor.margin)
            tasks.append(self._noslip_task)
        # stance feet of each tracked frame [n, F]: under solver.lag_keep the frames of a stance leg (the foot and the
        # tracked links between it and the root) and the root keep no lag while the foot's contact weight is up (the
        # stance rows, not the catch-up of an earlier lag, then move them)
        feet = list(foot_points) if self.no_slip else []
        parents = np.asarray(robot.parent_idxs)
        self._lag_feet = np.zeros((n, len(feet)))
        for k_f, foot in enumerate(feet):
            j = model.link_joint_index(foot)
            chain = set()
            while j >= 0:
                chain.add(int(j))
                j = int(parents[j]) if j > 0 else -1
            for i, fj in enumerate(self._frame_joints):
                self._lag_feet[i, k_f] = float(int(fj) in chain)

        so = cfg.solver
        kwargs = {"converge_max_iters": cfg.solver.converge_max_iters, "converge_tol": cfg.solver.converge_tol}
        # SCA-local smoothing acts on the capsule self-collision pairs: none without them (self-collision off or
        # another selection), so it is then left out
        use_sca = so.sca_smooth_weight > 0 and self.sc_caps is not None
        use_cap = so.cap_smooth_weight > 0 or so.cap_smooth_root_weight > 0
        self._sca_spec = self._vcap_spec = None
        lag_spec = (
            {"keep": float(so.lag_keep), "feet": self._lag_feet, "frame_joints": np.asarray(self._frame_joints)}
            if so.lag_keep > 0
            else None
        )
        if so.root_smooth_weight > 0 or use_sca or use_cap or lag_spec is not None:
            # velocity reference terms: root_smooth_weight on the root translation (frax's v[:3], world frame; its
            # reference: see SolverSpec.root_smooth_weight), sca_smooth_* on the joints of nearly touching capsule
            # pairs, cap_smooth_* on the joints near their speed cap, their chains and the root translation
            self.solver = AccelSmoothSolver(
                robot,
                tasks,
                constraints,
                regularization=reg,
                solver_tol=so.solver_tol,
                accel_weight=np.where(np.arange(robot.nv) < 3, so.root_smooth_weight, 0.0),
            )
            vm = np.asarray(robot.velocity_mask, dtype=bool)  # [joint, v]; joint i moves coordinate i
            nf = robot.nv_floating
            if use_sca:
                # [P, 2] frax joint of each capsule
                owners = np.asarray(self.sc_caps.joint_idx)[np.asarray(self.sc_caps.pairs)]
                mask = (vm[owners[:, 0]] | vm[owners[:, 1]]).astype(np.float64)
                mask[:, :nf] = 0.0  # actuated joints only
                self._sca_spec = {
                    "caps": self.sc_caps,
                    "pair_mask": mask,
                    "weight": so.sca_smooth_weight,
                    "near": so.sca_smooth_near,
                    "decay": so.sca_smooth_decay,
                }
            if use_cap:
                chain = (vm | vm.T).astype(np.float64)  # coordinate i: its ancestors and descendants
                chain[:nf, :], chain[:, :nf] = 0.0, 0.0
                self._vcap_spec = {
                    "v_max": np.concatenate([np.full(nf, np.inf), self.v_max]),
                    "chain": chain,
                    "weight": so.cap_smooth_weight,
                    "root_weight": so.cap_smooth_root_weight,
                    "near": so.cap_smooth_near,
                    "decay": so.cap_smooth_decay,
                }
            self.retargeter = AccelSmoothRetargeter(
                self.solver,
                preprocess,
                initial_q,
                steps=so.steps_per_frame,
                sca=self._sca_spec,
                vcap=self._vcap_spec,
                lag=lag_spec,
                sc_correct=self._sc_correction,
                **kwargs,
            )
        else:
            self.solver = DiffIKSolver(robot, tasks, constraints, regularization=reg, solver_tol=so.solver_tol)
            self.retargeter = (
                MultiStepRetargeter(
                    self.solver,
                    preprocess,
                    initial_q,
                    steps=so.steps_per_frame,
                    sc_correct=self._sc_correction,
                    **kwargs,
                )
                if so.steps_per_frame > 1 or self._sc_correction is not None
                else Retargeter(self.solver, preprocess, initial_q, **kwargs)
            )
        self.preprocess = preprocess
        self._initial_q = initial_q
        self._can_use_packed_tape = (
            not self.floor or (self.floor_sphere_idxs is not None and len(self.floor_sphere_idxs) == 0)
        ) and (not self.self_collision or self.sc_caps is not None)

    def capsule_self_collision(self) -> Any:
        """The self-collision CBF on the capsules of ``self_collision.capsules`` (selection ``"capsules"``): every
        capsule pair of the sphere set's self-collision link pairs plus ``extra_pairs``, without the YAML's
        ``exclude_pairs`` (pairs whose geometry cannot collide but whose capsules can); with
        ``zero_pose_clearance`` each pair keeps ``min(margin, d0)``, ``d0`` its distance at the default pose, where
        an overlap (``d0 < 0``) is kept only for links whose collision spheres overlap there too
        (:func:`~emr.tasks.locomotion.constraints.build_capsule_self_collision`)."""
        from emr.tasks.locomotion.constraints import build_capsule_self_collision

        return build_capsule_self_collision(self.model, self.config.self_collision, cfg_name=self.config.name)

    def body_floor_points(self, exclude: Any = ()) -> dict[str, np.ndarray]:
        """Floor points of the links other than ``exclude`` (the feet) from ``floor.constraint.body_points``:
        ``{link: [P, 3]}`` in link frames (empty when it is off)."""
        if self.config.floor.body_points is None:
            return {}
        try:
            return self.model.load_body_floor_points(self.config.floor.body_points, exclude=exclude)
        except ValueError as exc:
            raise ValueError(f"{self.config.name}: {exc}") from exc

    # ------------------------------------------------------------------ inputs
    def clip_params(self, motion: HumanMotion) -> ClipParams:
        """Uniform scale and floor drop of a motion (see the config docstring): ``leg_scale =
        upper_scale`` = robot (leg + upper) over human (leg + upper) chain length."""
        hl, hu = (
            float(np.mean([chain_length([motion.rest_point(p) for p in c]) for c in spec.human]))
            for spec in (self.config.scaling.leg, self.config.scaling.upper)
        )
        s = sum(self._robot_lengths) / (hl + hu)
        ankle = float(np.mean([motion.rest_height(a) for a in self.config.floor.human_ankles]))
        return ClipParams(s, s, s * (ankle + motion.floor_z) - self.model.config.ankle_height, hl, hu, ankle)

    def foot_contacts(self, motion: HumanMotion) -> np.ndarray:
        """Contact labels ``[T, F]`` of the human feet of ``contact_lock`` (see the config)."""
        from emr.eval.locomotion import human_foot_contacts

        cl = self.config.contact_lock
        return human_foot_contacts(
            motion.positions[:, motion.indices(cl.ankles)],
            motion.positions[:, motion.indices(cl.toes)],
            motion.fps,
            cl.height_margin,
            cl.speed_thresh,
            cl.floor_percentile,
        )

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
        poses = (
            self.with_arm_frames(motion, motion.poses(self.pose_joints, self.pose_rot_joints))
            if self.config.arm_frames.enabled
            else motion.poses(self.pose_joints, self.pose_rot_joints)
        )
        enabled = self.config.contact_lock.enabled
        contact = self.foot_contacts(motion) if enabled else None
        gate = self.contact_gate(motion) if enabled else None
        params = params if params is not None else self.clip_params(motion)
        return self.frames_from_poses(poses, motion.fps, params, contact=contact, contact_gate=gate)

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
        out = poses.copy()
        t_len = len(poses)
        k = cl.target_lock_frames
        m = cl.target_lock_settle
        # quintic smoothstep: no jump in acceleration
        r_k, r_m = (
            x**3 * (10 - 15 * x + 6 * x**2) for x in (np.arange(1, k + 1) / (k + 1), np.arange(1, m + 1) / (m + 1))
        )
        for f, ankle in enumerate(cl.ankles):
            idx = [i for i, h in enumerate(self.pose_joints) if h == ankle]
            if not idx:
                continue
            xy = poses[:, idx[0], :2]
            offset = np.zeros((t_len, 2))
            for a, b in contact_intervals(contact[:, f], cl.min_frames):
                anchor = xy[a:b].mean(axis=0)
                s0 = max(a - k, 0)
                e = min(b + k, t_len)
                n = min(m, b - a)
                offset[s0:a] += r_k[k - (a - s0) :, None] * (anchor - xy[a])
                offset[b:e] += r_k[::-1][: e - b, None] * (anchor - xy[b - 1])
                fin = np.zeros(b - a)  # the follow-in weight: 1 - fade of the motion since touch-down
                fout = np.zeros(b - a)  # the follow-out weight: fade-in of the motion up to lift-off
                fin[:n], fout[b - a - n :] = 1.0 - r_m[:n], 1.0 - r_m[:n][::-1]
                offset[a:b] += (
                    (anchor - xy[a:b]) + fin[:, None] * (xy[a:b] - xy[a]) + fout[:, None] * (xy[a:b] - xy[b - 1])
                )
            for i in idx:
                out[:, i, :2] = poses[:, i, :2] + offset
        return out

    def root_targets(self, poses: np.ndarray, params: ClipParams) -> np.ndarray:
        """Root-frame FrameTask targets ``[T, 3]`` of poses ``[T, m, 7]`` (the root row of ``preprocess``'s
        ``frame_pos``, in numpy: per-clip calls of the JAX ``preprocess`` cost a dispatch per op)."""
        from scipy.spatial.transform import Rotation

        hip_idx, root, rot_offset, root_offset = self._root_target_spec
        poses = np.asarray(poses, dtype=np.float64)
        tgt = (
            params.leg_scale * poses[:, hip_idx, :3].mean(axis=1)
            + (Rotation.from_quat(poses[:, root, 3:7], scalar_first=True).as_matrix() @ rot_offset) @ root_offset
        )
        tgt[:, 2] -= params.floor_dz
        return tgt

    def with_arm_frames(self, motion: HumanMotion, poses: np.ndarray) -> np.ndarray:
        """``poses`` with the rotations of the frames tracking an ``arm_frames`` shoulder or elbow
        replaced by :func:`~emr.tasks.locomotion.arms.bone_arm_rotations` (on the
        canonical arm direction of ``rest_calibration`` when it is enabled)."""
        from scipy.spatial.transform import Rotation

        from emr.tasks.locomotion.arms import bone_arm_rotations

        af, rc, poses = (
            self.config.arm_frames,
            self.config.rest_calibration,
            np.array(poses, dtype=np.float64, copy=True),
        )
        for chain in af.chains:
            upper, fore = bone_arm_rotations(
                motion.rotations,
                motion.positions,
                motion.indices(chain),
                af.forward,
                af.blend_deg,
                reference=rc.bones[chain[0]][1] if rc.enabled and chain[0] in rc.bones else None,
            )
            for name, rot in ((chain[0], upper), (chain[1], fore)):
                for k, rj in enumerate(self.pose_rot_joints):
                    if rj == name:
                        poses[:, k, 3:] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        return poses

    def frames_from_poses(
        self,
        poses: np.ndarray,
        fps: float,
        params: ClipParams,
        contact: np.ndarray | None = None,
        contact_gate: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Solver input from raw poses ``[T, m, 7]`` in :attr:`pose_joints` order (smoothed here);
        ``contact [T, F]`` (human foot contact labels) gives the no-slip task its weights, ``contact_gate [T, F]``
        (:meth:`contact_gate`, optional) scales them inside the contacts."""
        from frax.ik import smooth_poses

        cfg, poses, cl = self.config, np.asarray(poses, dtype=np.float64), self.config.contact_lock
        if cfg.sigma_rot > 0 or cfg.sigma_pos > 0:
            poses = smooth_poses(poses, 1.0 / fps, sigma_pos=cfg.sigma_pos, sigma_rot=cfg.sigma_rot)
        if contact is not None and cl.target_lock_frames > 0:  # contact_lock.target_lock_frames
            poses = self.lock_stance_targets(poses, contact)
        out = {"poses": poses, "params": np.broadcast_to(params.vector(), (len(poses), 3)).copy()}
        if self.no_slip:  # the task's per-step contact weights (none in contact without labels)
            out["contact"] = (
                contact_weights(contact, cl.min_frames, cl.blend_frames, cl.ramp_in_frames, contact_gate)
                if contact is not None
                else np.zeros((len(poses), len(cl.ankles)))
            )
        if cfg.solver.root_smooth_weight > 0:
            # root target velocity (m/s; frame t moves the root from the target of t-1 to t)
            out["root_vel"] = np.concatenate(
                [np.zeros((1, 3)), np.diff(self.root_targets(out["poses"], params), axis=0) * fps], axis=0
            )
        return out

    # ------------------------------------------------------------------ solve
    def offline(self, fps: float, devices: int = 1, bucket: int | None = None) -> Any:
        """frax ``OfflineRetargeter`` on the first ``devices`` CPU devices (cached)."""
        from frax.ik import OfflineRetargeter

        bucket, avail = int(bucket if bucket is not None else self.config.solver.bucket), jax.devices("cpu")
        if devices > len(avail):
            raise ValueError(
                f"{devices} devices requested, JAX has {len(avail)} CPU devices; "
                "call solvers.set_cpu_device_count before JAX initialises"
            )
        key = (float(fps), int(devices), bucket)
        if key not in self._offline:
            self._offline[key] = OfflineRetargeter(self.retargeter, 1.0 / fps, bucket=bucket, devices=avail[:devices])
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
            group = order[g : g + n]
            length = -(-lengths[group[0]] // offline.bucket) * offline.bucket
            batch = jax.tree.map(
                lambda *x: np.stack(x),
                *[
                    _pad_with_last_frame(c, length)
                    for c in ([clips[i] for i in group] + [clips[group[0]]] * (n - len(group)))
                ],
            )
            leaves, structure = jax.tree.flatten(batch)
            key = (structure, tuple(x.shape for x in leaves))
            if key not in offline.compiled:
                t0 = time.perf_counter()
                offline.compiled[key] = offline.retarget.lower(batch).compile()
                offline.compile_time += time.perf_counter() - t0
        return offline.compile_time - before

    def _get_packed_runner(self, fps: float, sample_clip: dict[str, np.ndarray]) -> tuple[dict[str, Any], float]:
        """The compiled kernels of the packed solve (cached per frame rate and input keys): ``init`` converges
        the first frames of :attr:`INIT_CHUNK` clips, ``scan`` runs :attr:`TAPE_BLOCK` frames of the clips laid
        back to back. Returns them and the compile seconds (0 when cached)."""
        import elastiqp.jax as eqp
        from frax.utils.rotation_utils import orientation_error_quat

        from emr.tasks.locomotion.constraints import (
            build_sole_floor_specs,
            k_smallest_1d,
            lag_keep_frames,
            lag_targets,
            sca_activity_xp,
            sole_floor_rows,
            vcap_step_xp,
        )

        keys = tuple(sorted(sample_clip.keys()))
        cache_key = (float(fps), keys)
        if (hit := self._packed_compiled.lookup(cache_key)) is not None:
            return hit, 0.0
        self._packed_compiled.make_room()

        cfg = self.config
        robot = self.model.robot
        so = self.config.solver
        nv = robot.nv
        nq = robot.nq
        n_fr = len(cfg.frames)
        steps = int(so.steps_per_frame)
        n_act = robot.nv - robot.nv_floating
        dt = 1.0 / float(fps)
        dt_init = 1.0 / float(cfg.gain)
        gain = float(cfg.gain)
        jl_gain = float(cfg.joint_limit_gain)
        fl_gain = float(cfg.floor.gain)
        fl_margin = float(cfg.floor.margin)
        root_sm_w = float(so.root_smooth_weight)
        solver_tol = float(so.solver_tol)
        v_max_step = self.v_max
        v_max_init = self.v_max * steps
        q_min = self.q_min
        q_max = self.q_max
        frame_joints = self._frame_joints
        reg_diag = self._reg_diag
        lag_keep = float(so.lag_keep)
        lag_feet = self._lag_feet
        wf_np = np.concatenate(
            [np.repeat(self._w_pos[:, None], 3, 1), np.repeat(self._w_rot[:, None], 3, 1)], axis=1
        ).reshape(-1)
        eye_act = np.hstack([np.zeros((n_act, robot.nv_floating)), np.eye(n_act)])
        G_box = np.vstack([eye_act, -eye_act])
        foot_specs = (
            build_sole_floor_specs(self.model, self._link_points_dict)
            if (self.floor and self._link_points_dict)
            else []
        )
        n_foot_rows = sum(len(ext) + kr for _, ext, _, kr in foot_specs)
        bcon = self._body_floor_con if self.floor else None
        sc_con = self.sc_caps if self.self_collision else None
        k_body = min(12, len(bcon.joint_idx)) if bcon is not None else 0
        k_sc = min(16, len(sc_con.pairs)) if sc_con is not None else 0
        noslip = self._noslip_task
        sca_spec = self._sca_spec
        vcap_spec = self._vcap_spec
        n_ineq = 2 * n_act + n_foot_rows + k_body + k_sc
        diag_idx = np.arange(nv)
        pen_arr = np.concatenate(
            [np.full(2 * n_act + n_foot_rows + k_body, 1e6)] + ([np.full(k_sc, float(sc_con.penalty))] if k_sc else [])
        )

        def lean_step(
            q_cur: jax.Array,
            ws_x: jax.Array,
            ws_z: jax.Array,
            ref: dict[str, jax.Array],
            v_max_lim: np.ndarray,
            step_dt: float,
            add_root_sm: bool,
            v_ref_root: jax.Array,
            lam_base: jax.Array,
            v_ref_local: jax.Array,
            act_prev: jax.Array | None,
            track: bool = True,
            pre: tuple[jax.Array, ...] | None = None,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            # pre: sc_pre(q_cur) when the caller has it (the frame's first step after the correction check)
            tfs = robot.joint_to_world_transforms(q_cur) if pre is None else pre[0]
            jv, jw = robot._joint_jacobians(tfs)
            q_act = q_cur[robot.nq_floating :]
            vmax_j = jnp.asarray(v_max_lim)
            G_list = [jnp.asarray(G_box)]
            h_list = [
                jnp.concatenate(
                    [
                        jnp.minimum(vmax_j, jl_gain * (jnp.asarray(q_max) - q_act)),
                        -jnp.maximum(-vmax_j, jl_gain * (jnp.asarray(q_min) - q_act)),
                    ]
                )
            ]
            if foot_specs:
                gf, hf, _ = sole_floor_rows(tfs, jv, jw, foot_specs, fl_gain, fl_margin)
                G_list.extend(gf)
                h_list.extend(hf)
            if k_body > 0 and bcon is not None:
                gb, hb = bcon.active_rows(tfs, jv, jw, k_body, fl_gain)
                G_list.append(gb)
                h_list.append(hb)
            act_out = jnp.zeros(nv, dtype=q_cur.dtype) if act_prev is None else act_prev
            lam_local = lam_base
            if k_sc > 0 and sc_con is not None:
                h_sc_all, pa_all, pb_all = sc_con.distances(tfs) if pre is None else pre[1:]
                if act_prev is not None and sca_spec is not None:
                    act_out = sca_activity_xp(h_sc_all, act_prev, sca_spec)
                    lam_local = lam_base + sca_spec["weight"] * act_out
                h_sck, isc_k = (h_sc_all, slice(None)) if k_sc >= len(sc_con.pairs) else k_smallest_1d(h_sc_all, k_sc)
                g_sc, h_sc = sc_con._rows_for(tfs, jv, jw, isc_k, h_sck, pa_all, pb_all, float(sc_con.gain))
                G_list.append(g_sc)
                h_list.append(h_sc)
            elif act_prev is not None and sca_spec is not None:
                lam_local = lam_base + sca_spec["weight"] * act_prev

            tfs_f = tfs[frame_joints]
            wf = jnp.asarray(wf_np) if "lag_w" not in ref else jnp.asarray(wf_np) * ref["lag_w"]
            v_des_f = jnp.concatenate(
                [
                    -gain * (tfs_f[:, :3, 3] - ref["frame_pos"]),
                    -gain * jax.vmap(orientation_error_quat)(tfs_f[:, :3, :3], ref["frame_rmat"]),
                ],
                axis=1,
            ).reshape(-1)
            wj = wf[:, None] * jnp.concatenate([jv[frame_joints], jw[frame_joints]], axis=1).reshape(6 * n_fr, nv)
            d_add = jnp.asarray(reg_diag) + lam_local
            # track False (the self-collision correction step): the tracked links are held where they are
            c = (-(wj.T @ (wf * v_des_f)) if track else 0.0) - lam_local * v_ref_local
            if add_root_sm and root_sm_w > 0.0:
                d_add, c = d_add.at[:3].add(root_sm_w), c.at[:3].add(-root_sm_w * v_ref_root)
            P = (wj.T @ wj).at[diag_idx, diag_idx].add(d_add)
            if noslip is not None:
                P, c = noslip.add_to_qp(
                    P,
                    c,
                    ref["contact"] if "contact" in ref else jnp.zeros(noslip.num_feet, dtype=q_cur.dtype),
                    tfs,
                    jv,
                    jw,
                )
            res = eqp.solve(
                P,
                c,
                jnp.concatenate(G_list, axis=0),
                jnp.concatenate(h_list, axis=0),
                penalty=jnp.asarray(pen_arr),
                eps_abs=solver_tol,
                warm_start=(ws_x, jnp.zeros(0, dtype=q_cur.dtype), ws_z),
                target_kappa=0.0,
                ruiz=False,
            )
            return robot.integrate(q_cur, res.x, step_dt), res.x, res.z, act_out

        corr = self._sc_correction
        z3c, znvc = np.zeros(3), np.zeros(nv)

        def sc_pre(q: jax.Array) -> tuple[jax.Array, ...]:
            """The joint frames and capsule distances of ``q`` (the correction check; the next frame's first step
            reuses them)."""
            tfs = robot.joint_to_world_transforms(q)
            return (tfs, *sc_con.distances(tfs))

        def sc_correct(
            q: jax.Array, pre: tuple[jax.Array, ...], ws_x: jax.Array, ws_z: jax.Array, ref: dict[str, jax.Array]
        ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            """The self-collision correction steps of a frame (``SelfCollisionSpec.correction_steps``): ``q`` and
            ``sc_pre(q)`` after them."""

            def fix(qp: tuple[jax.Array, tuple[jax.Array, ...]]) -> tuple[jax.Array, tuple[jax.Array, ...]]:
                qn = lean_step(
                    qp[0], ws_x, ws_z, ref, v_max_step, corr["dt"], False, z3c, znvc, znvc, None, False, qp[1]
                )[0]
                return qn, sc_pre(qn)

            for _ in range(corr["steps"]):
                q, pre = jax.lax.cond(pre[1].min() < -corr["tol"], fix, lambda qp: qp, (q, pre))
            return q, pre

        def carry0(
            q0: jax.Array, wx0: jax.Array, wz0: jax.Array, tgt: tuple[jax.Array, jax.Array] | None = None
        ) -> tuple[Any, ...]:
            """The scan carry of a clip's first frame (with ``sc_pre(q0)`` under the correction steps and the frame's
            FrameTask targets ``tgt`` under ``lag_keep``)."""
            z_vp = jnp.zeros((steps, nv), dtype=q0.dtype)
            z_act = jnp.zeros(nv, dtype=q0.dtype)
            out = (q0, wx0, wz0, z_vp, z_act, z_act) + ((sc_pre(q0),) if corr is not None else ())
            if lag_keep > 0.0:
                if tgt is None:
                    tgt = (
                        jnp.zeros((n_fr, 3), dtype=q0.dtype),
                        jnp.broadcast_to(jnp.eye(3, dtype=q0.dtype), (n_fr, 3, 3)),
                    )
                out = (*out, tgt)
            return out

        max_init_iters = min(int(so.converge_max_iters), 45)
        init_tol = float(so.converge_tol)

        def init_fn(batch_firsts: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
            refs = jax.vmap(self.preprocess)(batch_firsts)
            q0 = jax.vmap(self._initial_q)(batch_firsts)
            bsz = q0.shape[0]
            z3 = jnp.zeros(3)
            znv = jnp.zeros(nv)

            def body(carry: Any) -> Any:
                qc, wxc, wzc, done, it = carry
                qn, vx, vz, _ = jax.vmap(
                    lambda q, x, z, r: lean_step(q, x, z, r, v_max_init, dt_init, False, z3, znv, znv, None)
                )(qc, wxc, wzc, refs)
                return (
                    jnp.where(done[:, None], qc, qn),
                    jnp.where(done[:, None], wxc, vx),
                    jnp.where(done[:, None], wzc, vz),
                    done | (jnp.max(jnp.abs(vx), axis=-1) <= init_tol),
                    it + 1,
                )

            return jax.lax.while_loop(
                lambda c: (~jnp.all(c[3])) & (c[4] < max_init_iters),
                body,
                (q0, jnp.zeros((bsz, nv)), jnp.zeros((bsz, n_ineq)), jnp.zeros(bsz, dtype=bool), jnp.int32(0)),
            )[:3]

        def scan_fn(
            init_carry: Any,
            block_frames: dict[str, jax.Array],
            is_start: jax.Array,
            init_q: jax.Array,
            init_wx: jax.Array,
            init_wz: jax.Array,
        ) -> tuple[Any, jax.Array]:
            def step_fn(carry: Any, xs: Any) -> tuple[Any, jax.Array]:
                q_c, wx_c, wz_c, v_prev, act_c, vact_c = carry[:6]
                pre_c = carry[6] if corr is not None else None
                fr, start_flag, q0_i, wx0_i, wz0_i = xs

                def on_cont(_: None) -> tuple[Any, jax.Array]:
                    ref = self.preprocess(fr)
                    ref_track = ref
                    if lag_keep > 0.0:  # the targets keep lag_keep of the error left at the end of the last frame
                        tfs_s = pre_c[0] if pre_c is not None else robot.joint_to_world_transforms(q_c)
                        keep = lag_keep_frames(lag_keep, lag_feet, ref.get("contact"))
                        lp, lr = lag_targets(tfs_s[frame_joints], *carry[-1], ref["frame_pos"], ref["frame_rmat"], keep)
                        ref_track = {
                            **ref,
                            "frame_pos": lp,
                            "frame_rmat": lr,
                            "lag_w": jnp.repeat(1.0 / jnp.sqrt(1.0 - keep), 6),
                        }
                    vact, lam_cap = (
                        vcap_step_xp(v_prev, vact_c, vcap_spec, robot.nv_floating)
                        if vcap_spec is not None
                        else (vact_c, jnp.zeros(nv, dtype=q_c.dtype))
                    )
                    qc = q_c
                    wxc = wx_c
                    wzc = wz_c
                    act = act_c
                    vs = []
                    r_vel = ref["root_vel"] if "root_vel" in ref else jnp.zeros(3, dtype=q_c.dtype)
                    for k in range(steps):
                        lam_k = (
                            lam_cap if k == 0 else lam_cap + (sca_spec["weight"] * act if sca_spec is not None else 0.0)
                        )
                        qc, wxc, wzc, act_k = lean_step(
                            qc,
                            wxc,
                            wzc,
                            ref_track,
                            v_max_step,
                            dt,
                            root_sm_w > 0.0,
                            r_vel if k == 0 else jnp.zeros(3, dtype=q_c.dtype),
                            lam_k,
                            v_prev[k],
                            act_c if k == 0 else None,
                            True,
                            pre_c if k == 0 else None,
                        )
                        act = act_k if k == 0 else act
                        vs.append(wxc)
                    out = (qc, wxc, wzc, jnp.stack(vs), act, vact)
                    if corr is not None:
                        qc, pre_n = sc_correct(qc, sc_pre(qc), wxc, wzc, ref)
                        out = (qc, *out[1:], pre_n)
                    if lag_keep > 0.0:
                        out = (*out, (ref["frame_pos"], ref["frame_rmat"]))
                    return out, qc

                def on_start(_: None) -> tuple[Any, jax.Array]:
                    if lag_keep > 0.0:
                        ref0 = self.preprocess(fr)
                        return carry0(q0_i, wx0_i, wz0_i, (ref0["frame_pos"], ref0["frame_rmat"])), q0_i
                    return carry0(q0_i, wx0_i, wz0_i), q0_i

                return jax.lax.cond(start_flag, on_start, on_cont, None)

            return jax.lax.scan(step_fn, init_carry, (block_frames, is_start, init_q, init_wx, init_wz))

        t0 = time.perf_counter()
        tb = self.TAPE_BLOCK
        ic = self.INIT_CHUNK
        c_init = (
            jax.jit(init_fn)
            .lower({k: np.broadcast_to(sample_clip[k][:1], (ic, *sample_clip[k].shape[1:])).copy() for k in keys})
            .compile()
        )
        c_scan = (
            jax.jit(scan_fn)
            .lower(
                carry0(jnp.zeros(nq).at[3].set(1.0), jnp.zeros(nv), jnp.zeros(n_ineq)),
                {k: np.broadcast_to(sample_clip[k][:1], (tb, *sample_clip[k].shape[1:])).copy() for k in keys},
                np.zeros(tb, dtype=bool),
                np.zeros((tb, nq)),
                np.zeros((tb, nv)),
                np.zeros((tb, n_ineq)),
            )
            .compile()
        )
        runner = self._packed_compiled[cache_key] = {
            "init": c_init,
            "scan": c_scan,
            "n_ineq": n_ineq,
            "keys": keys,
            "carry0": jax.jit(carry0).lower(jnp.zeros(nq).at[3].set(1.0), jnp.zeros(nv), jnp.zeros(n_ineq)).compile(),
        }
        gc.collect()
        trim_heap()
        return runner, time.perf_counter() - t0

    def _solve_packed_tape(
        self, clips: list[dict[str, np.ndarray]], fps: float
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        """Solve clips with the packed kernels of :meth:`_get_packed_runner` on one device; ``q`` per clip and
        the timing of :meth:`retarget_frames`."""
        runner, compile_s = self._get_packed_runner(fps, clips[0])
        t_start = time.perf_counter()
        c_init = runner["init"]
        c_scan = runner["scan"]
        n_ineq = runner["n_ineq"]
        keys = runner["keys"]
        nq = self.model.robot.nq
        nv = self.model.robot.nv
        ic = self.INIT_CHUNK
        tb = self.TAPE_BLOCK
        init_batches = [
            c_init({k: np.stack([m[k][0] for m in (sub + [sub[-1]] * (ic - len(sub)))], axis=0) for k in keys})
            for s in range(0, len(clips), ic)
            for sub in (clips[s : s + ic],)
        ]
        sub_lens = [min(ic, len(clips) - s) for s in range(0, len(clips), ic)]
        q0s, wx0s, wz0s = (
            np.concatenate([np.asarray(b[idx])[:ln] for b, ln in zip(init_batches, sub_lens, strict=True)])
            for idx in range(3)
        )

        lens = [len(c["poses"]) for c in clips]
        tot = sum(lens)
        tot_pad = max(tb, -(-tot // tb) * tb)
        flat = {
            k: (np.concatenate([arr, np.repeat(arr[-1:], tot_pad - tot, axis=0)]) if tot_pad > tot else arr)
            for k in keys
            for arr in (np.concatenate([c[k] for c in clips]),)
        }
        is_start = np.zeros(tot_pad, dtype=bool)
        init_q = np.zeros((tot_pad, nq))
        init_wx = np.zeros((tot_pad, nv))
        init_wz = np.zeros((tot_pad, n_ineq))
        starts = np.cumsum([0, *lens[:-1]])
        is_start[starts], init_q[starts], init_wx[starts], init_wz[starts] = True, q0s, wx0s, wz0s

        carry = runner["carry0"](jnp.asarray(q0s[0]), jnp.asarray(wx0s[0]), jnp.asarray(wz0s[0]))
        q_chunks = []
        for s in range(0, tot_pad, tb):
            carry, q_blk = c_scan(
                carry,
                {k: flat[k][s : s + tb] for k in keys},
                is_start[s : s + tb],
                init_q[s : s + tb],
                init_wx[s : s + tb],
                init_wz[s : s + tb],
            )
            q_chunks.append(np.asarray(q_blk))
        q_all = np.concatenate(q_chunks)[:tot]
        solve_s = max(time.perf_counter() - t_start, 1e-12)
        return [q_all[st : st + ln] for st, ln in zip(starts, lens, strict=True)], {
            "compile_s": compile_s,
            "solve_s": solve_s,
            "frames": tot,
            "padded_frames": tot_pad,
            "fps": tot / solve_s,
            "devices": 1,
        }

    def retarget_frames(
        self, clips: Sequence[dict[str, np.ndarray]], fps: float, devices: int = 1, bucket: int | None = None
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        """Solve clips of solver input (same fps); returns ``q`` per clip and timing.

        Every shape is compiled first; ``solve_s`` is the wall time of the solve alone (padding to
        the bucket included), ``fps`` the clip frames over it.
        """
        clip_list = list(clips)
        if not clip_list:
            return [], {"compile_s": 0.0, "solve_s": 0.0, "frames": 0, "padded_frames": 0, "fps": 0.0, "devices": 0}
        if devices == 1 and self._can_use_packed_tape and len({tuple(sorted(c.keys())) for c in clip_list}) == 1:
            return self._solve_packed_tape(clip_list, fps)
        offline = self.offline(fps, devices, bucket)
        compile_s = self._precompile(offline, clip_list)
        t0 = time.perf_counter()
        qs = offline(clip_list)
        solve = max(time.perf_counter() - t0, 1e-12)
        frames = sum(len(c["poses"]) for c in clip_list)
        return qs, {
            "compile_s": compile_s,
            "solve_s": solve,
            "frames": frames,
            "padded_frames": sum(-(-len(c["poses"]) // offline.bucket) * offline.bucket for c in clip_list),
            "fps": frames / solve,
            "devices": min(devices, len(clip_list)),
        }

    def retarget(self, motion: HumanMotion, bucket: int | None = None) -> LocomotionResult:
        """Retarget one clip sequentially on one CPU device."""
        return self.retarget_many([motion], devices=1, bucket=bucket)[0]

    def retarget_many(
        self, motions: Sequence[HumanMotion], devices: int = 1, bucket: int | None = None
    ) -> list[LocomotionResult]:
        """Retarget clips, batched over ``devices`` CPU devices (clips grouped by frame rate).

        ``devices = 1`` solves the clips one after the other on one device. The timing of each
        result is the timing of its whole batch call (``batch_*`` keys; ``batch_index`` numbers the
        batches, one per frame rate).
        """
        results = {}
        by_fps = {}
        for i, m in enumerate(motions):
            by_fps.setdefault(float(m.fps), []).append(i)
        for batch, (fps, idx) in enumerate(by_fps.items()):
            params = [self.clip_params(motions[i]) for i in idx]
            qs, timing = self.retarget_frames(
                [self.frames(motions[i], p) for i, p in zip(idx, params, strict=True)], fps, devices, bucket
            )
            timing["index"] = batch
            for i, p, q in zip(idx, params, qs, strict=True):
                meta: dict[str, Any] = {
                    "human_model": motions[i].human_model,
                    "human_meta": dict(motions[i].meta),
                    "config": self.config.path,
                    "robot_config": self.model.config.path,
                    "spheres": self.model.spheres,
                    "self_collision": self.self_collision,
                    "floor_constraint": self.floor,
                    "clip_params": p.to_dict(),
                }
                if self.floor_point_links:
                    meta["floor_point_links"] = list(self.floor_point_links)
                if self.body_point_links:
                    meta["floor_body_point_links"] = list(self.body_point_links)
                results[i] = LocomotionResult(
                    self.model.name,
                    float(motions[i].fps),
                    np.asarray(q, dtype=np.float64),
                    list(self.model.joint_names),
                    self.model.config.root_link,
                    {f"batch_{k}": float(v) for k, v in timing.items()},
                    meta,
                )
        gc.collect()
        trim_heap()
        return [results[i] for i in range(len(motions))]

    def smooth(
        self,
        result: LocomotionResult,
        window: int | None = None,
        order: int | None = None,
        envelope_sigma: float | None = None,
    ) -> LocomotionResult:
        """A smoothed copy of a solved result (optional output filter, off by default; see
        :mod:`emr.tasks.locomotion.postfilter`): a Savitzky-Golay filter of ``window``
        frames on the joints and the root, joints clipped to the config's limits, the solved frames kept where
        the filter would bring two links closer than they are allowed to be (the self-collision geometry of
        :meth:`sanity`) or move a joint faster than the solve's speed limit, and a smooth root lift that keeps
        the robot's lowest floor point (the geometry of the floor constraint) no lower than in ``result``. The
        lift is left out without the floor constraint.
        ``result`` is not changed; the copy records the filter and its statistics in ``meta["post_filter"]``
        and its time in ``timing["post_filter_s"]``."""
        from emr.tasks.locomotion import postfilter

        t0 = time.perf_counter()
        robot = self.model.robot
        lowest = None
        if self.floor and robot.has_collision_data:

            def lowest(q: np.ndarray) -> np.ndarray:
                return self._sanity_per_frame(q, only="lowest")["lowest"]

        self_distance = None
        if self.sc_caps is not None or robot.has_sc_data:

            def self_distance(q: np.ndarray) -> np.ndarray:
                return self._sanity_per_frame(q, only="self_dist")["self_dist"]

        q, stats = postfilter.smooth_trajectory(
            result.q,
            self.q_min,
            self.q_max,
            lowest,
            self_distance,
            max_step=self.v_max * self.config.solver.steps_per_frame / result.fps,  # v_max is per solver step
            window=postfilter.DEFAULT_WINDOW if window is None else window,
            order=postfilter.DEFAULT_ORDER if order is None else order,
            envelope_sigma=postfilter.DEFAULT_ENVELOPE_SIGMA if envelope_sigma is None else envelope_sigma,
        )
        return LocomotionResult(
            robot=result.robot,
            fps=result.fps,
            q=q,
            joint_names=list(result.joint_names),
            root_link=result.root_link,
            timing={**result.timing, "post_filter_s": time.perf_counter() - t0},
            meta={**result.meta, "post_filter": {"type": "savgol", **stats}},
        )

    def sanity(self, q: np.ndarray, floor_tol: float = 1e-3) -> dict[str, float]:
        """Quick checks of a trajectory with the robot's own model (not the evaluation metrics):
        non-finite values, joint-limit violation (rad, robot limits and the config's limits), root
        height, the lowest collision sphere bottom (m, < 0 is below the floor; the floor points instead
        of the spheres of links that have them) and the share of frames with a sphere more than
        ``floor_tol`` below it, foot end-effector heights, and the
        closest self-collision pair distance when the model has self-collision pairs."""
        robot, q = self.model.robot, np.asarray(q, dtype=np.float64)
        joints = q[:, robot.nq_floating :]
        lo = np.asarray(robot.actuated_joint_lower_limits)
        hi = np.asarray(robot.actuated_joint_upper_limits)
        rz0, rz50, rz100 = (float(x) for x in np.percentile(q[:, 2], [0, 50, 100]))
        pf = self._sanity_per_frame(q)
        fz0, fz5, fz50 = (float(x) for x in np.percentile(pf["feet"].min(axis=1), [0, 5, 50]))
        out: dict[str, float] = {
            "frames": float(len(q)),
            "nonfinite": float(np.count_nonzero(~np.isfinite(q))),
            "limit_violation_robot": float(max(0.0, (lo - joints).max(), (joints - hi).max())),
            "limit_violation_config": float(max(0.0, (self.q_min - joints).max(), (joints - self.q_max).max())),
            "root_z_min": rz0,
            "root_z_median": rz50,
            "root_z_max": rz100,
            "foot_ee_z_min": fz0,
            "foot_ee_z_p5": fz5,
            "foot_ee_z_median": fz50,
        }
        if "bottom" in pf:
            out["sphere_bottom_min"], out["frames_below_floor"] = (
                float(pf["bottom"].min()),
                float(np.mean(pf["bottom"] < -floor_tol)),
            )
        if "self_dist" in pf:
            out["self_collision_min_dist"], out["frames_self_collision"] = (
                float(pf["self_dist"].min()),
                float(np.mean(pf["self_dist"] < -1e-9)),  # 1 nm: round-off at the zero pose
            )
        return out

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
            frame_fn = {None: self._sanity_frame, "lowest": self._lowest_frame, "self_dist": self._self_dist_frame}[
                only
            ]
            kernels[only] = jax.pmap(jax.vmap(frame_fn)) if nd > 1 else jax.jit(jax.vmap(frame_fn))
        kernel = kernels[only]
        t = len(q)
        c = self.SANITY_CHUNK
        block = self.SANITY_CHUNK * nd
        parts = []
        for s in range(0, t, block):
            chunk = q[s : s + block]
            padded = (
                np.concatenate([chunk, np.repeat(chunk[-1:], block - len(chunk), axis=0)])
                if len(chunk) < block
                else chunk
            )
            res = kernel(jnp.asarray(padded.reshape(nd, c, -1) if nd > 1 else padded))
            parts.append(
                {
                    k: np.asarray(v).reshape(block, *np.shape(v)[2 if nd > 1 else 1 :])[: len(chunk)]
                    for k, v in res.items()
                }
            )
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _sanity_frame(self, q: jax.Array) -> dict[str, jax.Array]:
        robot = self.model.robot
        tfs = robot.joint_to_world_transforms(q)
        out = {"feet": jnp.stack([robot._left_foot_transform(tfs)[2, 3], robot._right_foot_transform(tfs)[2, 3]])}
        if robot.has_collision_data:
            out["bottom"] = self._bottom(tfs)
        if self.sc_caps is not None or robot.has_sc_data:
            out["self_dist"] = self._self_dist(tfs)
        return out

    def _bottom(self, tfs: jax.Array) -> jax.Array:
        """Lowest collision sphere bottom of a pose (m); the floor points instead of the spheres of their links."""
        robot = self.model.robot
        if self.floor_sphere_idxs is None:
            return (robot._link_collision_positions(tfs)[..., 2] - jnp.asarray(robot.flat_collision_radii)).min()
        # mesh feet (other links): their floor points, not their spheres
        tfs_u = tfs[self._sanity_u_joints]
        pts_min = jnp.min(
            jnp.where(
                self._sanity_valid,
                tfs_u[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs_u[:, 2, :3], jnp.asarray(self._sanity_padded_pts)),
                jnp.inf,
            )
        )
        return (
            jnp.minimum(
                (robot._link_collision_positions(tfs)[..., 2] - jnp.asarray(robot.flat_collision_radii))[
                    self.floor_sphere_idxs
                ].min(),
                pts_min,
            )
            if len(self.floor_sphere_idxs) > 0
            else pts_min
        )

    def _self_dist(self, tfs: jax.Array) -> jax.Array:
        """Closest self-collision distance of a pose (m; capsules or sphere pairs, zero-pose clearance applied)."""
        if self.sc_caps is not None:
            return (self.sc_caps.distances(tfs)[0] + jnp.asarray(self.sc_caps_shift)).min()
        d = self.model.robot._self_collision_distances(tfs)
        return (d if self.sc_offset is None else d - jnp.asarray(self.sc_offset)).min()

    def _lowest_frame(self, q: jax.Array) -> dict[str, jax.Array]:
        """The ``bottom`` of :meth:`_sanity_frame` alone (the floor lift of :meth:`smooth`)."""
        return {"lowest": self._bottom(self.model.robot.joint_to_world_transforms(q))}

    def _self_dist_frame(self, q: jax.Array) -> dict[str, jax.Array]:
        """The ``self_dist`` of :meth:`_sanity_frame` alone (the self-collision guard of :meth:`smooth`)."""
        return {"self_dist": self._self_dist(self.model.robot.joint_to_world_transforms(q))}


__all__ = [
    "ClipParams",
    "LocomotionRetargeter",
    "chain_length",
    "contact_intervals",
    "contact_weights",
    "farthest_points",
]
