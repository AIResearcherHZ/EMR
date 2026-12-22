"""The MANO hand-object optimizer: a coupled Gauss-Newton solve over a whole clip.

Every iteration linearizes the one-sided bounds of :mod:`.bounds` per frame, solves them together with the prior and the
temporal smoothness as one system over the clip, and damps the frames that got deeper. The final correction is then
faded out around every frame it would leave deeper in the object than the input.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import grey_erosion, uniform_filter1d

from emr.datasets.bodies import object_bodies
from emr.datasets.grab import MIRROR_X
from emr.geometry import so3
from emr.tasks.dexterous.surface_polish import CHUNK, TAIL_CHUNK, grid_args, polish_batches
from emr.tasks.mano_opt import bounds
from emr.tasks.mano_opt import kinematics as kin
from emr.tasks.mano_opt.result import ManoOptResult, ManoOptSettings
from emr.tasks.mano_opt.scene import SceneBody, object_scene
from emr.tasks.mano_opt.smoothing import solve_smooth

DAMPING, DAMPING_DECAY = 1.0, 3.0
TAPER_FRAMES, ACCEPT_ROUNDS = 6, 2
_DIAG = np.arange(kin.NUM_DOF)


@dataclass(frozen=True)
class HandTrack:
    """One hand of a clip in right-hand form (a left hand mirrored across x = 0, with the object it holds).

    ``rotvec [T, 16, 3]``: the axis-angle of every joint, ``pose_mean [48]`` included.
    """

    model: kin.HandModel
    vertex_region: np.ndarray
    vertex_palmar: np.ndarray
    rotvec: np.ndarray
    pose_mean: np.ndarray
    transl: np.ndarray
    scene: Sequence[SceneBody]
    mirrored: bool = False

    @classmethod
    def from_mano(cls, mano_inputs: dict[str, Any], scene: Sequence[SceneBody], mirrored: bool = False) -> HandTrack:
        """From ``{"adapter", "global_orient", "hand_pose", "transl"}`` (a shaped ``ManoAdapter``: no betas)."""
        adapter, transl = mano_inputs["adapter"], np.asarray(mano_inputs["transl"], np.float64)
        T = len(transl)
        pose = np.concatenate([np.reshape(mano_inputs[k], (T, -1)) for k in ("global_orient", "hand_pose")], 1)
        labels, mean = adapter.reference_labels(), np.asarray(adapter.model.pose_mean, np.float64)
        return cls(
            model=kin.hand_model(adapter.model),
            vertex_region=np.asarray(labels["vertex_region"]),
            vertex_palmar=np.asarray(labels["vertex_palmar"]),
            rotvec=(pose + mean).reshape(T, 16, 3),
            pose_mean=mean,
            transl=transl,
            scene=scene,
            mirrored=mirrored,
        )

    def moved(self, delta: np.ndarray) -> dict[str, np.ndarray]:
        """The MANO parameters of the track corrected by ``delta [T, 51]`` (axis-angles nearest the input's)."""
        T = len(delta)
        R = so3.rodrigues(delta[:, 3:].reshape(T, 16, 3).astype(np.float64)) @ so3.rodrigues(self.rotvec)
        rotvec = so3.axis_angle_nearest(so3.quat_log(so3.matrix_to_quat(R)), self.rotvec)
        pose = rotvec.reshape(T, -1) - self.pose_mean
        return {"global_orient": pose[:, :3], "hand_pose": pose[:, 3:], "transl": self.transl + delta[:, :3]}


@dataclass(frozen=True)
class _State:
    """A hand moved by ``delta [T, 51]``: the placed ``hands`` per batch, worst ``depth [T]`` (mm), capsule ``ends``."""

    delta: np.ndarray
    hands: list[bounds.Hand]
    depth: np.ndarray
    ends: np.ndarray


class _HandSolve:
    """One hand's problem, cut into batches of fixed size (the last frame repeated to fill the last one)."""

    def __init__(self, programs: dict[str, Any], st: ManoOptSettings, track: HandTrack, other_radius: Any):
        self.programs, self.st, self.track = programs, st, track
        T = len(track.transl)
        batches = polish_batches(T)
        self.index = [np.minimum(np.arange(a, a + n), T - 1) for a, n in batches]
        self.used = [min(n, T - a) for a, n in batches]
        self.model = jax.tree.map(jnp.asarray, track.model)
        self.bodies = tuple(
            bounds.Grid(*(jnp.asarray(x, jnp.float32) for x in grid_args(body.grid))) for body in track.scene
        )
        P = np.stack([np.asarray(body.poses, np.float64) for body in track.scene], 1)
        self.frame = bounds.Frame(
            *(x.astype(np.float32) for x in (so3.rodrigues(track.rotvec), track.transl, P[..., :3, :3], P[..., :3, 3])),
            other_radius=None if other_radius is None else np.broadcast_to(other_radius, (T, len(other_radius))),
        )
        self.patches = tuple(map(jnp.asarray, bounds.patch_table(track.vertex_region[track.model.ends[:, 0]])))
        self.palmar = jnp.asarray(track.vertex_palmar)
        self.weights = jnp.asarray(
            [st.penetration_weight, st.contact_weight, st.finger_gap_weight, st.hand_gap_weight], jnp.float32
        )
        prior = np.repeat([1e3 * st.translation_weight, st.rotation_weight, st.finger_weight], [3, 3, kin.NUM_DOF - 6])
        self.prior = prior.astype(np.float32) ** 2
        self.damping, self.accepted_mm = np.zeros(T, np.float32), st.tolerance_mm + st.slack_mm

    def _frames(self, i: np.ndarray, other_ends: np.ndarray | None) -> bounds.Frame:
        ends = None if other_ends is None else other_ends[i]
        return jax.tree.map(lambda x: x[i], self.frame)._replace(other_ends=ends)

    def _run(self, program: str, *args: Any) -> Any:
        return jax.block_until_ready(self.programs[program](*args))

    def _place(self, i: np.ndarray, delta: np.ndarray) -> bounds.Hand:
        return self._run("place", self.model, self.bodies, self._frames(i, None), delta)

    def _reference(self, i: np.ndarray, hand: bounds.Hand, other_ends: np.ndarray | None) -> bounds.Reference:
        keep = np.float32(self.st.keep_mm)
        return self._run("reference", self.model.capsule_radius, self._frames(i, other_ends), hand, self.palmar, keep)

    def _linearize(
        self, i: np.ndarray, ref: bounds.Reference, hand: bounds.Hand, other_ends: np.ndarray | None
    ) -> bounds.Rows:
        frames, tolerance = self._frames(i, other_ends), np.float32(self.st.tolerance_mm)
        return self._run("linearize", self.model, self.bodies, frames, ref, hand, self.patches, tolerance, self.weights)

    def warm_up(self, size: int) -> None:
        """Run every program once on a batch of ``size`` frames."""
        i, zero = np.zeros(size, int), np.zeros((size, kin.NUM_DOF), np.float32)
        hand = self._place(i, zero)
        ends = None if self.frame.other_radius is None else np.asarray(hand.ends)[i]
        self._run("normal", self._linearize(i, self._reference(i, hand, ends), hand, ends), zero)

    def place(self, delta: np.ndarray, last: _State | None = None, changed: np.ndarray | None = None) -> _State:
        """The hand at ``delta``; batches without a ``changed`` frame are taken from ``last``."""
        T = len(delta)
        hands: list[Any] = [None] * len(self.index) if last is None else list(last.hands)
        depth = np.zeros(T) if last is None else last.depth.copy()
        ends = np.zeros((T, bounds.NUM_CAPSULES, 2, 3), np.float32) if last is None else last.ends.copy()
        for b, (i, n) in enumerate(zip(self.index, self.used, strict=True)):
            if changed is None or changed[i].any():
                hands[b] = self._place(i, delta[i])
                depth[i[:n]] = np.asarray(hands[b].d)[:n].min(1) * -1.0
                ends[i[:n]] = np.asarray(hands[b].ends)[:n]
        return _State(delta, hands, depth, ends)

    def start(self) -> _State:
        return self.place(np.zeros((len(self.track.transl), kin.NUM_DOF), np.float32))

    def fix_references(self, start: _State, other_ends: np.ndarray | None) -> None:
        """Take the contacts and gaps to keep from the input motion."""
        self.refs = [self._reference(i, h, other_ends) for i, h in zip(self.index, start.hands, strict=True)]

    def direction(self, state: _State, other_ends: np.ndarray | None) -> np.ndarray:
        """The Gauss-Newton step ``[T, 51]``; each round re-picks the active bounds at the previous round's step."""
        rows = [
            self._linearize(i, r, h, other_ends) for i, r, h in zip(self.index, self.refs, state.hands, strict=True)
        ]
        step = np.zeros_like(state.delta)
        for _ in range(self.st.active_set_rounds):
            out = [self._run("normal", r, step[i]) for i, r in zip(self.index, rows, strict=True)]
            H, g = (np.concatenate([np.asarray(o[k])[:n] for o, n in zip(out, self.used, strict=True)]) for k in (0, 1))
            rhs = np.einsum("tij,tj->ti", H, state.delta + step) - g + self.damping[:, None] * self.prior * state.delta
            H[:, _DIAG, _DIAG] += (1.0 + self.damping[:, None]) * self.prior
            step = solve_smooth(H, rhs, self.prior, self.st.smoothness) - state.delta
        return step

    def advance(self, state: _State, other_ends: np.ndarray | None) -> _State:
        """One Gauss-Newton iteration. A frame whose step made it deeper takes its next steps damped (shorter, by the
        prior's metric), less and less so while they help.
        """
        trial = self.place(state.delta + self.direction(state, other_ends))
        worse = trial.depth > np.maximum(state.depth, self.accepted_mm)
        self.damping = np.where(worse, DAMPING, self.damping / DAMPING_DECAY).astype(np.float32)
        return trial

    def accept(self, state: _State, start: _State) -> _State:
        """Monotone acceptance: ``state`` with its correction faded out around the frames it leaves deeper in the object
        than they came (above ``tolerance_mm + slack_mm``).
        """
        limit, keep = np.maximum(start.depth, self.accepted_mm), np.ones(len(state.delta))
        for _ in range(ACCEPT_ROUNDS):
            worse = state.depth > limit
            if not worse.any():
                return state
            keep = np.minimum(keep, grey_erosion(1.0 - worse, 2 * TAPER_FRAMES + 1))
            scale = uniform_filter1d(keep, 2 * TAPER_FRAMES + 1)[:, None].astype(np.float32)
            state = self.place(scale * state.delta, state, scale[:, 0] < 1.0)
        worse = state.depth > limit
        return self.place(np.where(worse[:, None], np.float32(0.0), state.delta), state, worse)


class ManoOptimizer:
    """Removes hand-object penetration from MANO clips; one instance compiles once and solves any number of clips."""

    def __init__(self, settings: ManoOptSettings | None = None):
        self.settings = settings or ManoOptSettings()
        self._programs = {
            "place": jax.jit(jax.vmap(bounds.place, in_axes=(None, None, 0, 0))),
            "reference": jax.jit(jax.vmap(bounds.reference, in_axes=(None, 0, 0, None, None))),
            "linearize": jax.jit(
                jax.vmap(
                    partial(bounds.linearize, blend_shapes=self.settings.exact_blend_shapes),
                    in_axes=(None, None, 0, 0, 0, None, None, None),
                )
            ),
            "normal": jax.jit(jax.vmap(bounds.normal_equations)),
        }
        self._compiled: set[Any] = set()

    def _compile(self, solves: Sequence[_HandSolve]) -> float:
        """Seconds spent compiling the programs these hands need (none for shapes solved before)."""
        t0 = time.perf_counter()
        for solve in solves:
            for size in (CHUNK, TAIL_CHUNK):
                key = (size, len(solves), *(g.values.shape for g in solve.bodies))
                if key not in self._compiled:
                    solve.warm_up(size)
                    self._compiled.add(key)
        return time.perf_counter() - t0

    def solve(self, tracks: Sequence[HandTrack]) -> list[ManoOptResult]:
        """Optimize one hand, or two hands of the same frames together (each keeps clear of the other)."""
        if len(tracks) not in (1, 2) or len({len(t.transl) for t in tracks}) != 1:
            raise ValueError("expected one hand, or two hands with the same number of frames")
        t0, st = time.perf_counter(), self.settings
        radii = [t.model.capsule_radius for t in tracks]
        solves = [_HandSolve(self._programs, st, t, r) for t, r in zip(tracks, _swapped(radii), strict=True)]
        compile_s = self._compile(solves)
        starts = [s.start() for s in solves]
        for solve, start, other in zip(solves, starts, _others(tracks, starts), strict=True):
            solve.fix_references(start, other)
        states = list(starts)
        for _ in range(st.iterations):
            for k, solve in enumerate(solves):
                states[k] = solve.advance(states[k], _others(tracks, states)[k])
        states = [solve.accept(state, start) for solve, state, start in zip(solves, states, starts, strict=True)]
        moved = [t.moved(s.delta) for t, s in zip(tracks, states, strict=True)]
        solve_s, frames = time.perf_counter() - t0 - compile_s, len(tracks[0].transl)
        report = {
            "settings": st.to_dict(),
            "compile_s": compile_s,
            "solve_s": solve_s,
            "solve_fps": frames / solve_s,
        }
        return [
            ManoOptResult(
                **m,
                template=np.asarray(t.model.template),
                depth_before_mm=np.maximum(b.depth, 0.0),
                depth_after_mm=np.maximum(s.depth, 0.0),
                side="left" if t.mirrored else "right",
                mirrored=t.mirrored,
                report=dict(report),
            )
            for t, m, b, s in zip(tracks, moved, starts, states, strict=True)
        ]


def _swapped(pair: Sequence[Any]) -> list[Any]:
    """The other hand's entry for each hand (``None`` for a single hand)."""
    return [pair[1], pair[0]] if len(pair) == 2 else [None]


def _others(tracks: Sequence[HandTrack], states: Sequence[_State]) -> list[np.ndarray | None]:
    """The other hand's capsule end points in each hand's own (possibly mirrored) world."""
    across = MIRROR_X.astype(np.float32) if len({t.mirrored for t in tracks}) == 2 else np.eye(3, dtype=np.float32)
    return [None if o is None else o.ends @ across for o in _swapped(states)]


def optimize_mano(
    mano_inputs: dict[str, Any],
    bodies: Sequence[Any],
    *,
    fps: float = 30.0,
    mirrored: bool = False,
    settings: ManoOptSettings | None = None,
    optimizer: ManoOptimizer | None = None,
    cache_dir: Any = None,
) -> ManoOptResult:
    """Optimize one hand ``{"adapter", "global_orient", "hand_pose", "transl"}`` holding ``bodies``
    (``emr.datasets.bodies.RigidBody``), in right-hand form. Pass the same ``optimizer`` for every clip of a batch.
    """
    verts, _ = mano_inputs["adapter"].forward(
        mano_inputs["global_orient"], mano_inputs["hand_pose"], transl=mano_inputs["transl"]
    )
    track, sdf_s = _track(mano_inputs, bodies, verts, fps, mirrored, cache_dir)
    [result] = (optimizer or ManoOptimizer(settings)).solve([track])
    result.report["sdf_s"] = sdf_s
    return result


def _track(mano_inputs, bodies, hand_vertices, fps, mirrored, cache_dir) -> tuple[HandTrack, float]:
    t0 = time.perf_counter()
    scene = object_scene(bodies, hand_vertices, fps, cache_dir)
    return HandTrack.from_mano(mano_inputs, scene, mirrored), time.perf_counter() - t0


def optimize_episode(
    *episodes: Any,
    settings: ManoOptSettings | None = None,
    optimizer: ManoOptimizer | None = None,
    cache_dir: Any = None,
) -> list[tuple[Any, ManoOptResult]]:
    """``(corrected episode, result)`` of a GRAB / ARCTIC / OakInk2 episode, or of a clip's right and left episodes
    solved together (load both with ``contact_hands="both"``, so that they share their frames).
    """
    tracks, sdf_s = [], 0.0
    for ep in episodes:
        if ep.mano_inputs is None:
            raise ValueError("the episode keeps no MANO inputs")
        mirrored = ep.meta.get("mirrored") is not None
        track, seconds = _track(ep.mano_inputs, object_bodies(ep), ep.hand.vertices, ep.hand.fps, mirrored, cache_dir)
        tracks.append(track)
        sdf_s += seconds
    results = (optimizer or ManoOptimizer(settings)).solve(tracks)
    out = []
    for ep, res in zip(episodes, results, strict=True):
        res.report["sdf_s"] = sdf_s
        out.append((with_motion(ep, res), res))
    return out


def with_motion(episode: Any, result: ManoOptResult) -> Any:
    """Copy of ``episode`` whose hand moves by ``result`` (in the episode's form: a left hand ``mirrored``)."""
    if result.mirrored != (episode.meta.get("mirrored") is not None):
        raise ValueError("the result and the episode are in different forms (see own_side / mirrored_form)")
    inputs = {**episode.mano_inputs, **{k: getattr(result, k) for k in ("global_orient", "hand_pose", "transl")}}
    hand = inputs["adapter"].sequence(
        inputs["global_orient"],
        inputs["hand_pose"],
        transl=inputs["transl"],
        fps=episode.hand.fps,
        meta={**episode.hand.meta, "mano_opt": result.report},
    )
    return replace(episode, hand=hand, meta={**episode.meta, "mano_opt": result.report}, mano_inputs=inputs)


__all__ = ["HandTrack", "ManoOptimizer", "optimize_episode", "optimize_mano", "with_motion"]
