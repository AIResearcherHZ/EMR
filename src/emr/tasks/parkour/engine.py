"""The parkour retargeter: a human parkour clip with its terrain to a humanoid on the scaled terrain.

:class:`ParkourRetargeter` composes the four stages (it does not derive from the locomotion retargeter):

0. :mod:`.scene`: the robot's terrain, its patches, the human's contact episodes and modes;
1. :mod:`.anchors`: the robot's contact anchors and the root path shift;
2. :mod:`.solver` / :mod:`.costs`: the trust-region SQP per frame with hard terrain, self-collision and joint-limit
   rows and the levelled objective (contact rows, :mod:`.interaction_mesh`, trunk orientation, bone directions);
3. :mod:`.traj_opt` (V6): one banded augmented-Lagrangian Gauss-Newton over the whole clip (or long overlapping
   windows), with stage 2 as its warm start; :mod:`.refine` (V5: smoothing, projection and a guard) when the
   config's ``traj_opt.enabled`` is off. ``refine=False`` leaves stage 3 out.

Only joint positions of the human are read. The result (:class:`~.result.ParkourResult`) carries the terrain, the
contact labels, the anchors with their patches and flags, the convergence statistics and the clip's misfit with its
terrain.
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from emr.robots.humanoid import HumanoidModel, load_humanoid
from emr.solvers.jax_setup import configure_jax_env, enable_x64
from emr.tasks.parkour import anchors as anchors_mod
from emr.tasks.parkour.config import (
    EFFECTOR_NAMES,
    ParkourConfig,
    check_terrain_scale,
    load_parkour_config,
)
from emr.tasks.parkour.result import ParkourResult
from emr.tasks.parkour.scene import ParkourScene, build_scene, flat_terrain_for, smooth_clip

SOLVER_NAME = "parkour_sqp"


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


# the per-frame contact targets of :func:`~.anchors.contact_targets` the frame arrays carry
_TARGET_KEYS = (
    "on", "act", "point", "normal", "heading", "mask", "height", "scale", "flat", "env_n", "env_t", "env_f", "env_y",
    "sole_normal", "corner_height",
)  # fmt: skip


def _face(link: str, joint: int, pts: np.ndarray, normal: np.ndarray, fwd: np.ndarray) -> anchors_mod.EffectorDims:
    """A bearing face of a link without a flat one: the supporting plane of its points ``pts [N, 3]`` (link frame)
    along ``normal``, with the centre of the points within 1 cm of it and four contact points around it (80 % of
    their extent along ``fwd`` and across)."""
    fwd = fwd - (fwd @ normal) * normal
    fwd = fwd / np.linalg.norm(fwd)
    left = np.cross(-normal, fwd)  # the face looks along the normal: up is -normal
    h = float((pts @ normal).max())
    band = pts[pts @ normal > h - 0.01]
    c = band.mean(axis=0)
    c = c + (h - c @ normal) * normal
    a = 0.8 * 0.5 * float(np.ptp(band @ fwd))
    b = 0.8 * 0.5 * float(np.ptp(band @ left))
    c = c + (0.5 * (band @ fwd).max() + 0.5 * (band @ fwd).min() - c @ fwd) * fwd
    c = c + (0.5 * (band @ left).max() + 0.5 * (band @ left).min() - c @ left) * left
    corners = np.stack([c - a * fwd + b * left, c - a * fwd - b * left, c + a * fwd + b * left, c + a * fwd - b * left])
    return anchors_mod.EffectorDims(link, joint, corners, c, normal, fwd, left, h, 2.5 * a, 2.5 * b)


def stub_axes(pts: np.ndarray, rot: np.ndarray, root_rot: np.ndarray, y: float) -> tuple[np.ndarray, np.ndarray]:
    """The two bearing directions of a hand without a palm, in its link frame: ``side``, towards the body's
    mid-plane at the zero pose, and ``end``, towards the link's far end (the tenth of its points ``pts [N, 3]``
    farthest from the wrist) across ``side``. ``rot`` / ``root_rot``: the link's and the root's rotations at the
    zero pose, ``y``: the link's offset to the root's left there. The evaluation uses the same two
    (:meth:`~emr.eval.parkour.DenseRobotSurface.effector`)."""
    side = rot.T @ (root_rot[:, 1] * (-1.0 if y >= 0 else 1.0))
    far = pts[np.argsort(np.linalg.norm(pts, axis=-1))[-max(len(pts) // 10, 1) :]].mean(axis=0)
    end = far - (far @ side) * side
    return side, end / np.linalg.norm(end)


def stub_faces(link: str, joint: int, pts: np.ndarray, tf: np.ndarray, root: np.ndarray) -> tuple[Any, Any]:
    """The two bearing faces of a stub hand (:func:`stub_axes`): its side, with the far end as its forward
    direction, and its far end, whose forward direction is the side (a hand on its end is a palm bent back by a
    right angle: the palm side looks where the fingers pointed). ``pts``: the link's envelope points (link frame),
    ``tf`` / ``root``: the link's and the root's frames at the zero pose."""
    y = float((tf[:3, 3] + tf[:3, :3] @ pts.mean(axis=0) - root[:3, 3]) @ root[:3, 1])
    side, end = stub_axes(pts, tf[:3, :3], root[:3, :3], y)
    return _face(link, joint, pts, side, end), _face(link, joint, pts, end, side)


def robot_dims(model: HumanoidModel, geom: Any, config: ParkourConfig) -> anchors_mod.RobotDims:
    """The robot's dimensions for the anchors and the root path (:class:`~.anchors.RobotDims`), from its geometry
    at the zero pose."""
    from emr.tasks.parkour.interaction_mesh import BODY_VERTEX_NAMES

    v = {n: i for i, n in enumerate(BODY_VERTEX_NAMES)}
    tfs = np.asarray(model.zero_pose_transforms())
    kp = geom.keypoints_world(tfs)
    rp = tfs[model.link_joint_index(config.pelvis_link), :3, :3]
    dist = lambda a, b: float(np.linalg.norm(kp[v[a]] - kp[v[b]]))  # noqa: E731
    faces: list[tuple[Any, ...]] = []
    root = tfs[model.link_joint_index(model.config.root_link)]
    for e in config.effectors:
        s = (geom.feet if e.kind == "foot" else geom.hands)[e.side]
        if s.link != e.robot[0]:
            raise ValueError(f"{config.name}: effector {e.name} names {e.robot[0]}, the robot's geometry {s.link}")
        ax = np.asarray(s.axes)
        if e.surface == "stub":
            faces.append(stub_faces(s.link, int(s.joint), np.asarray(geom.links[s.link].envelope), tfs[s.joint], root))
            continue
        faces.append(
            (
                anchors_mod.EffectorDims(
                    s.link,
                    int(s.joint),
                    np.asarray(s.corners),
                    np.asarray(s.center),
                    np.asarray(s.normal),
                    ax[:, 0],
                    ax[:, 1],
                    float(s.height),
                    float(s.length),
                    float(s.width),
                ),
            )  # fmt: skip
        )
    robot = model.robot
    names = model.joint_names
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)

    def limits(key: str) -> tuple[float, float]:
        i = next(i for i, n in enumerate(names) if key in n and "left" in n)
        return float(lo[i]), float(hi[i])

    return anchors_mod.RobotDims(
        effectors=tuple(f[0] for f in faces),
        faces=tuple(faces),
        leg=dist("l_hip", "l_knee") + dist("l_knee", "l_ankle"),
        arm=dist("l_shoulder", "l_elbow") + dist("l_elbow", "l_wrist"),
        hips=np.stack([rp.T @ (kp[v[k]] - kp[v["pelvis"]]) for k in ("l_hip", "r_hip")]),
        shoulders=np.stack([rp.T @ (kp[v[k]] - kp[v["pelvis"]]) for k in ("l_shoulder", "r_shoulder")]),
        hand_reach=dist("l_wrist", "l_palm"),
        ankle_pitch=limits("ankle_pitch"),
        ankle_roll=limits("ankle_roll"),
    )


class ParkourRetargeter:
    """Human parkour clip with terrain -> humanoid configurations on the scaled terrain.

    Args:
        robot: registry name (``"unitree_g1"``), robot config path or a built :class:`HumanoidModel`.
        config: a :class:`ParkourConfig`, a config path, or None for the registered config of
            ``(human_model, robot)``.
        human_model: the human model of the registered config (``"parc"``).
        self_collision: capsule self-collision rows.
        terrain_scale: overrides the config's (``"leg"``, ``"chain"`` or a number).
        refine: overrides the config's ``refine.enabled``: False leaves stage 3 (the trajectory optimisation and
            the V5 refine) out.
    """

    task = "parkour"

    def __init__(
        self,
        robot: str | os.PathLike[str] | HumanoidModel = "unitree_g1",
        config: ParkourConfig | str | os.PathLike[str] | None = None,
        human_model: str = "parc",
        self_collision: bool = True,
        terrain_scale: str | float | None = None,
        refine: bool | None = None,
        direct: bool | None = None,
    ) -> None:
        from dataclasses import replace

        configure_jax_env()
        enable_x64()
        if isinstance(config, ParkourConfig):
            cfg = config
        elif config is not None:
            cfg = load_parkour_config(config)
        else:
            name = robot.name if isinstance(robot, HumanoidModel) else Path(str(robot)).stem
            cfg = load_parkour_config(human_model, name)
        if terrain_scale is not None:
            cfg = replace(cfg, terrain_scale=check_terrain_scale(terrain_scale))
        if refine is not None:
            cfg = replace(cfg, refine=replace(cfg.refine, enabled=bool(refine)))
        if direct is not None:
            cfg = replace(cfg, traj_opt=replace(cfg.traj_opt, direct=bool(direct)))
        self.config = self.parkour_config = cfg
        extra = cfg.self_collision.extra_pairs if self_collision else ()
        self.model = robot if isinstance(robot, HumanoidModel) else load_humanoid(robot, extra_pairs=extra)
        if self.model.name != cfg.robot:
            raise ValueError(f"config {cfg.name} is for {cfg.robot}, not {self.model.name}")
        self.self_collision = bool(self_collision)
        from emr.tasks.locomotion.constraints import (
            build_capsule_self_collision,
            resolve_humanoid_limits_and_damping,
        )
        from emr.tasks.parkour.robot_geom import build_parkour_robot_geometry
        from emr.tasks.parkour.solver import FrameSolver

        self.geom = build_parkour_robot_geometry(self.model)
        self.dims = robot_dims(self.model, self.geom, cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.q_min, self.q_max, self.v_max, _ = resolve_humanoid_limits_and_damping(self.model, cfg)
        self.sc_caps = None
        self.sc_caps_shift: Any = 0.0
        if self.self_collision and cfg.self_collision.capsules:
            caps = build_capsule_self_collision(self.model, cfg.self_collision, cfg_name=cfg.name)
            pm = caps.offset - caps.radius[caps.pairs[:, 0]] - caps.radius[caps.pairs[:, 1]]
            self.sc_caps = caps
            self.sc_caps_shift = pm - np.minimum(pm, 0.0) if cfg.self_collision.zero_pose_clearance else pm
        self.solver = FrameSolver(
            self.model, self.geom, cfg, self.dims, self.sc_caps, self.q_min, self.q_max, self.v_max
        )

    # ------------------------------------------------------------------ stage 0 and 1
    def prepare(self, clip: Any) -> dict[str, Any]:
        """Stages 0 and 1 of a clip (any frame rate that subsamples to the config's): the scene, the anchors, the
        interaction mesh and the solver's per-frame arrays."""
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation

        from emr.tasks.parkour.frames import bone_directions, position_frames
        from emr.tasks.parkour.interaction_mesh import (
            InteractionMeshSettings,
            build_interaction_mesh,
            human_body_vertices,
        )

        cfg, spec = self.config, self.config.solver
        if clip.motion.human_model != cfg.human_model:
            raise ValueError(f"config {cfg.name} is for {cfg.human_model} motions, not {clip.motion.human_model}")
        human_meta = dict(clip.meta)
        clip = smooth_clip(clip, cfg.scene.smooth)
        if abs(clip.motion.fps - cfg.fps) > 1e-6:
            clip = clip.resample(cfg.fps)
        motion = clip.motion
        t_len = motion.num_frames
        ramp = cfg.scene.ramp
        scene = build_scene(clip, cfg, {"leg": self.dims.leg, "arm": self.dims.arm})
        anchors = anchors_mod.plan_anchors(scene, self.dims, cfg.anchors)
        # interaction mesh (human frame and scale in, robot world out)
        human_terrain = clip.terrain if clip.terrain is not None else flat_terrain_for(np.asarray(motion.positions))
        patches = scene.contact_patches(cfg.scene.mesh_ramp)
        body = human_body_vertices(motion, patches, ankle_height=scene.ankle_height, hinge=scene.hinge)
        leg = abs(scene.terrain_scale - scene.sigma) < 1e-12
        mesh = build_interaction_mesh(
            body,
            scene.terrain_candidates(human_terrain),
            scene.sigma,
            terrain_scale="leg" if leg else scene.terrain_scale,
            contacts=patches,
            settings=InteractionMeshSettings(),
        )
        pelvis_rot, trunk_rot = position_frames(motion)
        plan = anchors_mod.plan_root(
            scene, anchors, self.dims, mesh.body_ref[:, 0], pelvis_rot, trunk_rot, cfg.anchors, cfg.scene.mesh_ramp
        )
        root = mesh.body_ref[:, 0] + plan.root_shift
        tg = anchors_mod.contact_targets(anchors, t_len, ramp, cfg.scene.ramp_hand, cfg.scene.release)
        bone = bone_directions(motion)
        # terrain edge points near the root, per frame
        seg = scene.seg
        e_all = np.concatenate([seg.convex_edges[::2].reshape(-1, 3), seg.corners.reshape(-1, 3)])
        n_e = int(spec.edge_points)
        edge = np.zeros((t_len, n_e, 3))
        edge_valid = np.zeros((t_len, n_e), dtype=bool)
        if len(e_all):
            d, i = cKDTree(e_all).query(root, k=min(n_e, len(e_all)), distance_upper_bound=1.1)
            d, i = d.reshape(t_len, -1), i.reshape(t_len, -1)
            ok = np.isfinite(d)
            edge[:, : d.shape[1]] = np.where(ok[..., None], e_all[np.minimum(i, len(e_all) - 1)], 0.0)
            edge_valid[:, : d.shape[1]] = ok
        # reference twist of the root between frames (world translation, body-frame rotation)
        twist = np.zeros((t_len, self.model.robot.nv))
        twist[1:, :3] = root[1:] - root[:-1]
        rel = np.einsum("tji,tjk->tik", pelvis_rot[:-1], pelvis_rot[1:])
        twist[1:, 3:6] = Rotation.from_matrix(rel).as_rotvec()
        # in contact the previous pose is the better start (the anchors hold it); the twist carries the flips
        twist[~scene.flight] = 0.0
        # the pace of the root: per frame the path's own step, how far the pelvis may end from where that step
        # carries it (so a body that fell behind catches up over frames), and the most the root may turn
        step_ref = np.zeros((t_len, 3))
        step_ref[1:] = root[1:] - root[:-1]
        speed = np.linalg.norm(step_ref, axis=-1)
        ps = spec
        step_cap = np.clip(ps.pace * speed, ps.pace * ps.pace_floor, ps.pace_max)
        step_cap = np.minimum(step_cap, np.maximum(ps.step_max - speed, ps.pace_floor))
        # (the root path's step differs from the human's by the change of the root shift: the whole step stays
        # within pace_ratio of the human's own, floored like the path's)
        human_speed = np.zeros(t_len)
        human_speed[1:] = np.linalg.norm(np.diff(mesh.body_ref[:, 0], axis=0), axis=-1)
        room = ps.pace_ratio * np.maximum(human_speed, ps.pace_floor) - speed
        step_cap = np.minimum(step_cap, np.maximum(room, 0.25 * ps.pace_floor))
        turn = np.zeros(t_len)
        turn[1:] = Rotation.from_matrix(rel).magnitude()
        rot_cap = np.clip(ps.pace_turn * turn, np.radians(ps.turn_floor), np.radians(ps.turn_max))
        step_cap[0], rot_cap[0] = 1e3, 1e3
        w = cfg.weights
        root_w = np.full(t_len, w.root)
        # the bearing face of each effector per frame (a stub hand has two)
        face = np.zeros((t_len, 4), dtype=np.int64)
        has = tg["index"] >= 0
        face[has] = np.array([a.face for a in anchors], dtype=np.int64)[tg["index"][has]]
        eff = {
            k: np.stack(
                [np.stack([np.asarray(getattr(f, k)) for f in self.dims.faces[e]])[face[:, e]] for e in range(4)],
                axis=1,
            )
            for k in ("corners", "center", "normal", "forward")
        }
        eff["center"][:, :2] = 0.0  # a foot is held at its link origin (the point over the anchor)
        swing_floor, swing_w = anchors_mod.swing_clearance(scene, tg, self.dims, cfg.anchors)
        anchors_mod.hanging_feet(tg, root, pelvis_rot, self.dims, cfg.anchors)
        anchors_mod.taper_contacts(tg, root, pelvis_rot, trunk_rot, self.dims, cfg.anchors)
        q_init = self.initial_pose(root[0], pelvis_rot[0])
        dt = 1.0 / float(cfg.fps)
        bone_w = (np.linalg.norm(bone, axis=-1) > 0.5).astype(np.float64)
        frames = {
            "A": mesh.A,
            "C": mesh.C,
            "K": mesh.K,
            "pelvis_rot": pelvis_rot,
            "torso_rot": trunk_rot,
            "bone_dir": bone,
            "bone_w": bone_w,
            "root": root,
            "root_w": root_w,
            **{k: tg[k] for k in _TARGET_KEYS},
            **{f"eff_{k}": v for k, v in eff.items()},
            "edge": edge,
            "edge_valid": edge_valid,
            "twist": twist,
            "step_ref": step_ref,
            "step_cap": step_cap,
            "rot_cap": rot_cap,
            "swing_floor": swing_floor,
            "swing_w": swing_w,
            "vel_w": np.concatenate([[0.0], np.ones(t_len - 1)]),
            "acc_w": np.concatenate([np.zeros(min(2, t_len)), np.full(max(t_len - 2, 0), w.accel)]),
            "vel_lim": np.concatenate([[1e3], np.full(t_len - 1, dt)]),
            # (stage 2 is the warm start of the trajectory optimisation when that follows: fewer iterations)
            "max_iters": np.concatenate([[spec.first_iters], np.full(t_len - 1, self.stage2_iters)]).astype(np.int32),
            "q_tgt": np.repeat(q_init[None], t_len, axis=0),
            # the motion rows' reference: one fixed pose (their rows are the joint step and its change)
            "q_tgt1": np.repeat(q_init[None], t_len, axis=0),
            "q_tgt2": np.repeat(q_init[None], t_len, axis=0),
            "q_alt": np.repeat(q_init[None], t_len, axis=0),
            "couple_root": np.zeros(t_len),
            "acc_root": np.full(t_len, w.accel_root),
            "trunk_w": np.ones(t_len),
            "post_w": np.ones(t_len),
            "prox_w": np.zeros(t_len),
            "prox_root": np.ones(t_len),
            "use_init": np.concatenate([[True], np.zeros(t_len - 1, dtype=bool)]),
            "sub_on": np.concatenate([[False], np.ones(t_len - 1, dtype=bool)]),
        }
        return {
            "clip": clip,
            "human_meta": human_meta,
            "scene": scene,
            "anchors": anchors,
            "plan": plan,
            "mesh": mesh,
            "targets": tg,
            "frames": frames,
            "q_init": q_init,
            "terrain": scene.terrain,
        }

    def initial_pose(self, pelvis: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """A start configuration: the pelvis vertex at ``pelvis`` with the frame ``rot``, the joints at rest."""
        from scipy.spatial.transform import Rotation

        st = self.solver.statics
        robot = self.model.robot
        tfs = np.asarray(self.model.zero_pose_transforms())
        base = np.asarray(robot.default_configuration, dtype=np.float64)
        # the pelvis vertex in the root frame at the zero pose
        r0 = Rotation.from_quat(base[3:7], scalar_first=True).as_matrix()
        j = int(st.kp_joint[0])
        local = r0.T @ (tfs[j, :3, 3] + tfs[j, :3, :3] @ st.kp_off[0] - base[:3])
        q = base.copy()
        quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        q[3:7] = quat if quat[0] >= 0 else -quat
        q[:3] = pelvis - rot @ local
        q[st.nq_fb :] = np.clip(st.q_rest, self.solver.q_min, self.solver.q_max)
        return q

    # ------------------------------------------------------------------ stages 2 and 3
    @property
    def stage3(self) -> str | None:
        """The stage 3 that runs: ``"traj_opt"`` (V6), ``"refine"`` (V5) or None (``refine=False``)."""
        if not self.config.refine.enabled:
            return None
        return "traj_opt" if self.config.traj_opt.enabled else "refine"

    @property
    def stage2_iters(self) -> int:
        """Stage 2's most iterations per frame: fewer when it is the warm start of the trajectory optimisation."""
        spec = self.config.solver
        return int(spec.warm_iters if self.stage3 == "traj_opt" else spec.max_iters)

    def solve(self, prepared: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
        """Stages 2 and 3 of a prepared clip: ``q [T, nq]``, the statistics (per-frame arrays of stage 2 under
        ``"frames"``, stage 3's under ``"refine"``: the trajectory optimisation's, or the V5 refine's when the
        config turns it off) and the timing (``refine_s``: stage 3 without its compilation)."""
        if self.stage3 == "traj_opt" and self.config.traj_opt.direct:
            from emr.tasks.parkour.fast_opt import solve as direct_solve

            return direct_solve(self, prepared)
        q, stats, timing = self.solver.solve(prepared["frames"], prepared["terrain"], prepared["q_init"])
        info: dict[str, Any] = {"frames": stats}
        if self.stage3 is not None and len(q) > 4:
            if self.stage3 == "traj_opt":
                from emr.tasks.parkour.traj_opt import optimize as stage3
            else:
                from emr.tasks.parkour.refine import refine as stage3

            t0 = time.perf_counter()
            q, info["refine"], t_ref = stage3(self, prepared, q)
            timing["refine_s"] = time.perf_counter() - t0 - t_ref.get("compile_s", 0.0)
            timing["compile_s"] += t_ref.get("compile_s", 0.0)
        timing["frames"] = int(len(q))
        timing["fps"] = float(len(q) / max(timing["solve_s"] + timing.get("refine_s", 0.0), 1e-9))
        return q, info, timing

    def result(
        self, prepared: dict[str, Any], q: np.ndarray, info: dict[str, Any], timing: dict[str, float]
    ) -> ParkourResult:
        """The :class:`ParkourResult` of a solved clip."""
        cfg, scene, plan = self.config, prepared["scene"], prepared["plan"]
        st = info["frames"]
        tol = 1e-3
        conv = {
            "iters_mean": float(np.mean(st["iters"])),
            "iters_max": int(np.max(st["iters"])),
            "violation_max_mm": float(np.max(st["violation_max"]) * 1e3),
            "infeasible_frames": [int(t) for t in np.flatnonzero(st["violation_max"] > tol)],
            "recovered_frames": int(np.sum(st["recovered"])),
            "frozen_frames": int(np.sum(st["frozen"])),
            "zero_step_frames": int(np.sum((st["accepted"] == 0) & (st["iters"] > 0))),
            "objective_mean": float(np.mean(st["objective"])),
        }
        meta = {
            "task": "parkour",
            "solver": SOLVER_NAME,
            "human_model": cfg.human_model,
            "human_meta": prepared["human_meta"],
            "config": cfg.path,
            "self_collision": self.self_collision,
            "terrain_scale": float(scene.terrain_scale),
            "terrain_scale_mode": cfg.terrain_scale,
            "clip_params": {"leg_scale": float(scene.sigma), "human_ankle_height": float(scene.ankle_height)},
            "terrain": "clip" if scene.has_terrain else "flat",
            "effectors": list(EFFECTOR_NAMES),
            "human_contact_frames": {n: int(scene.labels[:, e].sum()) for e, n in enumerate(EFFECTOR_NAMES)},
            "anchors": [a.to_dict() for a in prepared["anchors"]],
            "anchor_stats": plan.stats,
            "convergence": conv,
            "refine": info.get("refine", {"enabled": False}),
            "human_terrain_misfit": scene.misfit,
        }
        return ParkourResult(
            robot=self.model.name,
            fps=float(cfg.fps),
            q=np.asarray(q, dtype=np.float64),
            joint_names=list(self.model.joint_names),
            root_link=self.model.config.root_link,
            timing={k: float(v) for k, v in timing.items()},
            meta=_jsonable(meta),
            terrain=scene.terrain,
            contacts=scene.labels.copy(),
        )

    def retarget(self, clip: Any) -> ParkourResult:
        """Retarget one clip (:class:`~emr.datasets.parc_ms.ParkourClip`)."""
        t0 = time.perf_counter()
        prepared = self.prepare(clip)
        prep_s = time.perf_counter() - t0
        q, info, timing = self.solve(prepared)
        return self.result(prepared, q, info, {**timing, "prepare_s": prep_s})

    def retarget_many(self, clips: list[Any]) -> list[ParkourResult]:
        return [self.retarget(c) for c in clips]

    # ------------------------------------------------------------------ checks with the robot's own model
    def self_distance(self, q: np.ndarray, chunk: int = 256) -> np.ndarray:
        """``[T]`` the closest capsule pair's distance per frame (m; below 0: the capsules overlap more than at the
        zero pose)."""
        import jax
        import jax.numpy as jnp

        if self.sc_caps is None:
            return np.full(len(q), np.inf)
        if not hasattr(self, "_self_kernel"):
            robot, caps, shift = self.model.robot, self.sc_caps, jnp.asarray(self.sc_caps_shift)
            self._self_kernel = jax.jit(
                jax.vmap(lambda x: (caps.distances(robot.joint_to_world_transforms(x))[0] + shift).min())
            )
        out = []
        q = np.asarray(q, dtype=np.float64)
        for s in range(0, len(q), chunk):
            c = q[s : s + chunk]
            pad = np.concatenate([c, np.repeat(c[-1:], chunk - len(c), axis=0)]) if len(c) < chunk else c
            out.append(np.asarray(self._self_kernel(jnp.asarray(pad)))[: len(c)])
        return np.concatenate(out)

    def _sanity_per_frame(self, q: np.ndarray, only: str | None = None) -> dict[str, np.ndarray]:
        """``{"self_dist": [T]}`` (the name the evaluation reads)."""
        return {"self_dist": self.self_distance(q)}


__all__ = ["SOLVER_NAME", "ParkourRetargeter", "ParkourScene", "flat_terrain_for", "robot_dims"]
