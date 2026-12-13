"""Thumb affine map of the geometric initializer (App. C, Eq. 8)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from scipy.optimize import least_squares

from emr.human.regions import BONES, FINGERS
from emr.paths import CACHE_DIR

if TYPE_CHECKING:
    from emr.human.hand import HumanHandSequence
    from emr.robots.hand_model import RobotHand

DEFAULT_BONE_WEIGHTS: tuple[float, float, float] = (0.5, 0.7, 1.0)
DEFAULT_NORMAL_WEIGHT, DEFAULT_RIDGE, DEFAULT_SWEEP_SHARE, DOMAIN_MARGIN = 1.0, 1e-6, 0.05, 0.05
DEFAULT_TRAIN_SEEDS, DEFAULT_HELDOUT_SEEDS = (0, 1, 2, 3, 4), (5, 6)
DEFAULT_SWEEP_SEEDS, DEFAULT_HELDOUT_SWEEP_SEEDS = tuple(range(8)), (100, 101, 102, 103)
SWEEP_RANGES_DEG = ((-40.0, 40.0), (-15.0, 45.0), (-5.0, 70.0), (-5.0, 70.0))
SWEEP_FRAMES, SWEEP_KEYFRAMES, DEFAULT_RESTARTS, DEFAULT_RESTART_COST = 90, 7, 8, 0.02
THUMB, THUMB_BONES = FINGERS[0], (1, 2, 3)
assert [BONES[b] for b in THUMB_BONES] == [(1, 2), (2, 3), (3, 4)]


def thumb_joint_names(robot: RobotHand) -> list[str]:
    """The robot's thumb joints in the robot's actuated (``theta``) order."""
    return [robot.joint_names[i] for i in sorted(robot.finger_joint_index[THUMB])]


def thumb_joint_indices(robot: RobotHand) -> np.ndarray:
    """``theta`` indices of :func:`thumb_joint_names`."""
    return np.asarray(sorted(robot.finger_joint_index[THUMB]), dtype=np.int64)


def _limits(robot: RobotHand) -> tuple[np.ndarray, np.ndarray]:
    idx = thumb_joint_indices(robot)
    return robot._q_lo_np[idx], robot._q_hi_np[idx]


@dataclass(eq=False)
class ThumbAffineMap:
    """``theta_thumb = A x + b`` of Eq. 8."""

    A: np.ndarray
    b: np.ndarray
    joint_names: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.A, self.b, self.joint_names = (
            np.asarray(self.A, np.float64),
            np.asarray(self.b, np.float64),
            [str(n) for n in self.joint_names],
        )
        if self.A.shape != (len(self.joint_names), 12) or self.b.shape != (len(self.joint_names),):
            raise ValueError(
                f"A must be [{len(self.joint_names)}, 12] and b [{len(self.joint_names)}], got {self.A.shape} and "
                f"{self.b.shape}"
            )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if (x := np.asarray(x, np.float64)).shape[-1] != 12:
            raise ValueError(f"x must be [..., 12], got {x.shape}")
        return x @ self.A.T + self.b

    def in_domain(self, x: np.ndarray, margin: float = DOMAIN_MARGIN) -> np.ndarray:
        """``bool[...]``: whether ``x[..., 12]`` lies in the training feature box (+ ``margin``)."""
        x = np.asarray(x, np.float64)
        return (
            np.ones(x.shape[:-1], bool)
            if ("x_min" not in self.meta or "x_max" not in self.meta)
            else np.all(
                (x >= np.asarray(self.meta["x_min"], np.float64) - margin)
                & (x <= np.asarray(self.meta["x_max"], np.float64) + margin),
                axis=-1,
            )
        )

    def to_json_dict(self) -> dict[str, Any]:
        """``{"A", "b", "joint_names", "meta"}`` with plain lists (float64 values round-trip exactly)."""
        return {"A": self.A.tolist(), "b": self.b.tolist(), "joint_names": list(self.joint_names), "meta": self.meta}

    def save(self, path: str | Path) -> Path:
        """Write an ``.npz`` (suffix added if missing) or, for a ``.json`` path, a JSON file (:meth:`to_json_dict`),
        atomically; returns the path.
        """
        p = Path(path)
        path = p if p.suffix in (".npz", ".json") else p.with_name(p.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.to_json_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            return path
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(
                    fh,
                    A=self.A,
                    b=self.b,
                    joint_names=np.asarray(self.joint_names, dtype=str),
                    meta=np.asarray(json.dumps(self.meta, sort_keys=True)),
                )
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> ThumbAffineMap:
        """Read a map written by :meth:`save`: ``.json`` or ``.npz`` (the ``.npz`` suffix may be omitted)."""
        if (path := Path(path)).suffix == ".json":
            d = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                A=np.asarray(d["A"], np.float64),
                b=np.asarray(d["b"], np.float64),
                joint_names=[str(n) for n in d["joint_names"]],
                meta=dict(d.get("meta", {})),
            )
        with np.load(
            path.with_name(path.name + ".npz") if (not path.is_file() and path.suffix != ".npz") else path,
            allow_pickle=False,
        ) as d:
            return cls(
                A=d["A"], b=d["b"], joint_names=[str(n) for n in d["joint_names"]], meta=json.loads(str(d["meta"]))
            )


def thumb_features_from_arrays(bones: np.ndarray, pad_normal: np.ndarray, R_init: np.ndarray) -> np.ndarray:
    """Eq. 8 features from raw arrays."""
    v = np.concatenate([np.asarray(bones, np.float64), np.asarray(pad_normal, np.float64)[:, None]], axis=1)
    return np.einsum("tji,tkj->tki", np.asarray(R_init, np.float64), v).reshape(len(v), 12)


def thumb_features(hand: HumanHandSequence, R_init: np.ndarray) -> np.ndarray:
    """``x[T, 12] = R_init^T [e_CMC->MCP, e_MCP->IP, e_IP->TIP, n_thumb]`` of Eq. 8."""
    return thumb_features_from_arrays(
        hand.bone_directions()[:, list(THUMB_BONES)], hand.pad_normals()[:, FINGERS.index(THUMB)], R_init
    )


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z, c, s = *axis, np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


class ThumbChain:
    """Rotation-only forward kinematics of the robot thumb (numpy, float64)."""

    def __init__(self, robot: RobotHand) -> None:
        kin, self.joint_names = robot.kinematics, thumb_joint_names(robot)
        var, by_child, self.links = (
            {n: k for k, n in enumerate(self.joint_names)},
            {j.child: j for j in kin.joints},
            [robot.config.fingers[THUMB].segment_links[s] for s in ("proximal", "middle", "distal")],
        )
        path, link = [], self.links[-1]
        while link in by_child:
            path.append(by_child[link])
            link = by_child[link].parent
        self._steps, self._link_step = [], {}
        for j in reversed(path):
            col_c = robot.joint_coupling[j.name] if j.type in ("revolute", "continuous") else None
            k = None if col_c is None else var.get(robot.joint_names[col_c[0]])
            self._steps.append(
                (
                    np.asarray(j.origin, np.float64)[:3, :3],
                    None if k is None else np.asarray(j.axis, np.float64),
                    k,
                    np.asarray([0.0, 1.0] if col_c is None else col_c[1], np.float64),
                )
            )
            self._link_step[j.child] = len(self._steps)
        if missing := [l for l in self.links if l not in self._link_step and l != kin.root_link]:
            raise ValueError(f"thumb links {missing} are not on one chain")
        la = robot.long_axis_local.detach().cpu().double().numpy()
        self._local = [la[robot.pad_index[l]] for l in self.links] + [robot._belly_np[FINGERS.index(THUMB)]]
        self._owner, (self.lower, self.upper) = [*self.links, self.links[-1]], _limits(robot)

    def directions(self, theta: np.ndarray, jacobian: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """``(d[4, 3], J[4, 3, 5])`` for one configuration ``theta[5]``."""
        theta, R, poly = np.asarray(theta, np.float64), np.eye(3), np.polynomial.polynomial
        rot_at, axes = {0: R}, []
        for s, (R0, axis, k, coef) in enumerate(self._steps, start=1):
            R = R @ R0
            if axis is not None:
                axes.append((s, k, R @ axis, float(poly.polyval(theta[k], poly.polyder(coef)))))
                R = R @ _rotation(axis, float(poly.polyval(theta[k], coef)))
            rot_at[s] = R
        d = np.stack([rot_at[self._link_step[l]] @ v for l, v in zip(self._owner, self._local, strict=True)])
        if not jacobian:
            return d, None
        J = np.zeros((4, 3, len(self.joint_names)))
        for i, l in enumerate(self._owner):
            for s, k, w, slope in axes:
                if s <= self._link_step[l]:
                    J[i, :, k] += slope * np.cross(w, d[i])
        return d, J


def _solve_one(
    chain: ThumbChain, target: np.ndarray, w: np.ndarray, starts: Sequence[np.ndarray]
) -> tuple[np.ndarray, float]:
    def fun(th):
        return (w[:, None] * (chain.directions(th)[0] - target)).ravel()

    def jac(th):
        return (w[:, None, None] * chain.directions(th, jacobian=True)[1]).reshape(12, -1)

    best, best_cost = None, np.inf
    for x0 in starts:
        res = least_squares(
            fun,
            np.clip(x0, chain.lower, chain.upper),
            jac=jac,
            bounds=(chain.lower, chain.upper),
            method="trf",
            x_scale=1.0,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=200,
        )
        best, best_cost = (res.x, float(res.cost)) if res.cost < best_cost - 1e-15 else (best, best_cost)
    assert best is not None
    return np.clip(best, chain.lower, chain.upper), best_cost


@overload
def solve_thumb_lstsq(
    robot: RobotHand,
    x: np.ndarray,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
    *,
    restarts: int = DEFAULT_RESTARTS,
    restart_cost: float = DEFAULT_RESTART_COST,
    seed: int = 0,
    theta0: np.ndarray | None = None,
    return_cost: Literal[False] = False,
) -> np.ndarray: ...


@overload
def solve_thumb_lstsq(
    robot: RobotHand,
    x: np.ndarray,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
    *,
    restarts: int = DEFAULT_RESTARTS,
    restart_cost: float = DEFAULT_RESTART_COST,
    seed: int = 0,
    theta0: np.ndarray | None = None,
    return_cost: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def solve_thumb_lstsq(
    robot: RobotHand,
    x: np.ndarray,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
    *,
    restarts: int = DEFAULT_RESTARTS,
    restart_cost: float = DEFAULT_RESTART_COST,
    seed: int = 0,
    theta0: np.ndarray | None = None,
    return_cost: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Per-frame weighted least squares of App. C over the thumb joints within limits."""
    x_arr = np.asarray(x, np.float64)
    single, x = x_arr.ndim == 1, x_arr.reshape(-1, 12)
    chain, w = ThumbChain(robot), np.asarray([*weights, w_n], np.float64)
    if w.shape != (4,):
        raise ValueError("need three bone weights and one normal weight")
    lo, hi, rng = chain.lower, chain.upper, np.random.default_rng(seed)
    starts = (
        [np.clip(np.zeros_like(lo), lo, hi), 0.5 * (lo + hi)]
        + [rng.uniform(lo, hi) for _ in range(max(0, restarts - 2))]
    )[: max(1, restarts)]
    out, costs, prev, prev_cost = np.zeros((len(x), len(chain.joint_names))), np.zeros(len(x)), None, np.inf
    for t, target in enumerate(x.reshape(-1, 4, 3)):
        th, c = _solve_one(
            chain,
            target,
            w,
            (([] if theta0 is None else [np.asarray(theta0, np.float64)]) + starts) if prev is None else [prev],
        )
        if prev is not None and c > prev_cost + restart_cost:
            th2, c2 = _solve_one(chain, target, w, starts)
            th, c = (th2, c2) if c2 < c else (th, c)
        out[t], costs[t], prev, prev_cost = th, c, th, c
    return ((out[0], costs[0]) if single else (out, costs)) if return_cost else (out[0] if single else out)


def angle_error_stats(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Absolute joint-angle error statistics in degrees."""
    err = np.degrees(np.abs(np.asarray(pred) - np.asarray(ref)))
    fmax = err.reshape(-1, err.shape[-1]).max(-1)
    return {
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "p95": float(np.percentile(err, 95)),
        "max": float(err.max()),
        "frame_max_mean": float(fmax.mean()),
        "frame_max_p95": float(np.percentile(fmax, 95)),
    }


def fit_thumb_map(
    robot: RobotHand,
    x: np.ndarray,
    theta: np.ndarray,
    ridge: float = DEFAULT_RIDGE,
    meta: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
) -> ThumbAffineMap:
    """Ridge regression of Eq. 8: ``argmin sum_t w_t ||A x_t + b - theta_t||^2 + ridge ||A||^2``."""
    x = np.asarray(x, np.float64).reshape(-1, 12)
    theta, names = np.asarray(theta, np.float64).reshape(len(x), -1), thumb_joint_names(robot)
    if theta.shape[1] != len(names) or ridge < 0:
        raise ValueError("invalid theta columns or negative ridge")
    T = len(x)
    w = np.full(T, 1.0 / T) if sample_weight is None else np.asarray(sample_weight, np.float64).reshape(T)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("sample_weight must be non-negative with a positive sum")
    w = w / w.sum()
    mx, mt = w @ x, w @ theta
    xc, tc = x - mx, theta - mt
    A = np.linalg.lstsq((xc * w[:, None]).T @ xc + ridge * np.eye(12), (xc * w[:, None]).T @ tc, rcond=None)[0].T
    m = ThumbAffineMap(
        A,
        mt - A @ mx,
        names,
        {
            "robot": robot.name,
            "ridge": float(ridge),
            "num_frames": int(T),
            "x_min": x.min(0).tolist(),
            "x_max": x.max(0).tolist(),
            "theta_min": theta.min(0).tolist(),
            "theta_max": theta.max(0).tolist(),
            **(meta or {}),
        },
    )
    m.meta.setdefault("train_error_deg", angle_error_stats(np.clip(m(x), *_limits(robot)), theta))
    return m


def _hand_thumb_xy(
    robot: RobotHand,
    hand: HumanHandSequence,
    W_R: np.ndarray,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    from emr.tasks.dexterous.init import wrist_rotation

    x = thumb_features(hand, wrist_rotation(hand, W_R))
    return x, solve_thumb_lstsq(robot, x, weights, w_n)


def human_thumb_data(
    robot: RobotHand,
    hands: Sequence[HumanHandSequence],
    frames_per_clip: int = 36,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eq. 8 features and App. C least-squares targets on recorded human hands."""
    if frames_per_clip < 1:
        raise ValueError("frames_per_clip must be >= 1")
    W_R, xs, ts, ids = robot.rest_palm_frame().detach().cpu().double().numpy(), [], [], []
    for k, hand in enumerate(hands):
        idx = np.unique(
            np.linspace(0, hand.num_frames - 1, min(int(frames_per_clip), hand.num_frames)).round().astype(np.int64)
        )
        x, th = _hand_thumb_xy(
            robot,
            dataclasses.replace(
                hand,
                keypoints=hand.keypoints[idx],
                vertices=hand.vertices[idx],
                vertex_normals=hand.vertex_normals[idx],
            ),
            W_R,
            weights,
            w_n,
        )
        xs.append(x), ts.append(th), ids.append(np.full(len(idx), k, np.int64))
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(ids)


def fit_thumb_map_on_hands(
    robot: RobotHand,
    hands: Sequence[HumanHandSequence],
    clip_ids: Sequence[str],
    *,
    frames_per_clip: int = 36,
    heldout: int = 4,
    ridge: float = DEFAULT_RIDGE,
    meta: dict[str, Any] | None = None,
) -> ThumbAffineMap:
    """Fit Eq. 8 on recorded human clips the App. C way (:func:`human_thumb_data`)."""
    if len(clip_ids) != len(hands):
        raise ValueError("one clip id per hand")
    start = time.perf_counter()
    x, theta, cl = human_thumb_data(robot, hands, frames_per_clip)
    info: dict[str, Any] = {
        "source": "human_clips",
        "train_clips": [str(c) for c in clip_ids],
        "frames_per_clip": int(frames_per_clip),
        "weights": [*DEFAULT_BONE_WEIGHTS, DEFAULT_NORMAL_WEIGHT],
        **(meta or {}),
    }
    if 0 < heldout < len(hands):
        held_ids = sorted(set(np.linspace(0, len(hands) - 1, heldout).round().astype(int).tolist()))
        held = np.isin(cl, held_ids)
        m_cv = fit_thumb_map(robot, x[~held], theta[~held], ridge=ridge)
        info.update(
            heldout_clips=[str(clip_ids[i]) for i in held_ids],
            heldout_frames=int(held.sum()),
            heldout_error_deg=angle_error_stats(np.clip(m_cv(x[held]), *_limits(robot)), theta[held]),
        )
    m = fit_thumb_map(robot, x, theta, ridge=ridge, meta=info)
    m.meta["fit_seconds"] = float(time.perf_counter() - start)
    return m


def synthetic_thumb_data(
    robot: RobotHand, presets: Sequence[str], seeds: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eq. 8 features and App. C least-squares targets on synthetic episodes."""
    from emr.human.synthetic import make_episode

    W_R = robot.rest_palm_frame().detach().cpu().double().numpy()
    rows = [
        (*_hand_thumb_xy(robot, make_episode(p, seed=int(s)).hand, W_R), f"{p}/{s}") for p in presets for s in seeds
    ]
    return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]), [r[2] for r in rows]


def synthetic_thumb_sweeps(
    robot: RobotHand,
    seeds: Sequence[int],
    *,
    frames: int = SWEEP_FRAMES,
    keyframes: int = SWEEP_KEYFRAMES,
    ranges_deg: Sequence[tuple[float, float]] = SWEEP_RANGES_DEG,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eq. 8 features and App. C targets on random smooth thumb sweeps of the synthetic hand."""
    from emr.human.synthetic import build_hand

    hand_model, W_R = build_hand(), robot.rest_palm_frame().detach().cpu().double().numpy()
    lo, hi = np.radians(np.asarray(ranges_deg, np.float64)).T
    u = np.linspace(0.0, keyframes - 1, frames)
    i = np.minimum(np.floor(u).astype(int), keyframes - 2)
    s = (u - i) ** 2 * (3.0 - 2.0 * (u - i))
    xs, ths, ids = [], [], []
    for seed in seeds:
        keys = np.random.default_rng([7919, int(seed)]).uniform(lo, hi, size=(keyframes, len(lo)))
        theta = np.zeros((frames, len(FINGERS), 4))
        theta[:, FINGERS.index(THUMB)] = keys[i] * (1.0 - s)[:, None] + keys[i + 1] * s[:, None]
        x, th = _hand_thumb_xy(
            robot, hand_model.sequence(theta, np.repeat(np.eye(4)[None], frames, axis=0), meta={}), W_R
        )
        xs.append(x), ths.append(th), ids.append(f"sweep/{seed}")
    return np.concatenate(xs), np.concatenate(ths), ids


def thumb_map_cache_key(
    robot: RobotHand,
    presets: Sequence[str],
    train_seeds: Sequence[int],
    heldout_seeds: Sequence[int],
    ridge: float,
    sweep_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    heldout_sweep_seeds: Sequence[int] = DEFAULT_HELDOUT_SWEEP_SEEDS,
    sweep_share: float = DEFAULT_SWEEP_SHARE,
) -> str:
    """Hash of everything :func:`fit_default_thumb_map` depends on."""
    import emr.human.hand as hand_module
    import emr.human.synthetic as synthetic_module
    import emr.tasks.dexterous.init as init_module

    h = hashlib.sha256()
    for j in robot.kinematics.joints:
        h.update(
            f"{j.name}|{j.type}|{j.parent}|{j.child}|{j.lower!r}|{j.upper!r}".encode()
            + np.asarray(j.origin, np.float64).tobytes()
            + np.asarray(j.axis, np.float64).tobytes()
        )
    for buf in (robot.long_axis_local, robot.belly_local, robot.palm_keypoints_rest):
        h.update((buf.detach().cpu().double().numpy().round(6) + 0.0).tobytes())
    for module in (synthetic_module, hand_module, init_module):
        h.update(Path(module.__file__).read_bytes())
    h.update(
        Path(__file__).read_bytes()
        + json.dumps(
            [
                list(presets),
                [int(s) for s in train_seeds],
                [int(s) for s in heldout_seeds],
                float(ridge),
                [int(s) for s in sweep_seeds],
                [int(s) for s in heldout_sweep_seeds],
                float(sweep_share),
            ]
        ).encode()
    )
    return h.hexdigest()[:16]


def fit_default_thumb_map(
    robot: RobotHand,
    *,
    presets: Sequence[str] | None = None,
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    heldout_seeds: Sequence[int] = DEFAULT_HELDOUT_SEEDS,
    ridge: float = DEFAULT_RIDGE,
    sweep_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    heldout_sweep_seeds: Sequence[int] = DEFAULT_HELDOUT_SWEEP_SEEDS,
    sweep_share: float = DEFAULT_SWEEP_SHARE,
) -> ThumbAffineMap:
    """Fit Eq. 8 on synthetic episodes (+ thumb sweeps) and record errors in ``meta``."""
    from emr.human.synthetic import PRESETS

    if not 0.0 <= sweep_share < 1.0:
        raise ValueError("sweep_share must be in [0, 1)")
    presets, start = (list(PRESETS) if presets is None else list(presets)), time.perf_counter()
    x, theta, ids = synthetic_thumb_data(robot, presets, train_seeds)
    weight, sweep_ids = np.full(len(x), 1.0 / len(x)), []
    if len(sweep_seeds) and sweep_share > 0.0:
        xs, ts, sweep_ids = synthetic_thumb_sweeps(robot, sweep_seeds)
        weight, x, theta = (
            np.concatenate([(1.0 - sweep_share) * weight, np.full(len(xs), sweep_share / len(xs))]),
            np.concatenate([x, xs]),
            np.concatenate([theta, ts]),
        )
    meta: dict[str, Any] = {
        "source": "emr.human.synthetic",
        "presets": presets,
        "train_seeds": [int(s) for s in train_seeds],
        "heldout_seeds": [int(s) for s in heldout_seeds],
        "sweep_seeds": [int(s) for s in sweep_seeds],
        "heldout_sweep_seeds": [int(s) for s in heldout_sweep_seeds],
        "sweep_share": float(sweep_share),
        "train_clips": ids + sweep_ids,
        "weights": [*DEFAULT_BONE_WEIGHTS, DEFAULT_NORMAL_WEIGHT],
        "cache_key": thumb_map_cache_key(
            robot, presets, train_seeds, heldout_seeds, ridge, sweep_seeds, heldout_sweep_seeds, sweep_share
        ),
    }
    m, (lo, hi) = fit_thumb_map(robot, x, theta, ridge=ridge, meta=meta, sample_weight=weight), _limits(robot)
    if len(heldout_seeds):
        xh, th, ids_h = synthetic_thumb_data(robot, presets, heldout_seeds)
        m.meta.update(
            heldout_clips=ids_h,
            heldout_frames=int(len(xh)),
            heldout_error_deg=angle_error_stats(np.clip(raw := m(xh), lo, hi), th),
            heldout_error_raw_deg=angle_error_stats(raw, th),
        )
    if len(heldout_sweep_seeds):
        xh, th, ids_h = synthetic_thumb_sweeps(robot, heldout_sweep_seeds)
        m.meta.update(heldout_sweep_clips=ids_h, heldout_sweep_error_deg=angle_error_stats(np.clip(m(xh), lo, hi), th))
    m.meta["fit_seconds"] = float(time.perf_counter() - start)
    return m


def is_default_fit(
    presets: Sequence[str] | None = None,
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    heldout_seeds: Sequence[int] = DEFAULT_HELDOUT_SEEDS,
    ridge: float = DEFAULT_RIDGE,
    sweep_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    heldout_sweep_seeds: Sequence[int] = DEFAULT_HELDOUT_SWEEP_SEEDS,
    sweep_share: float = DEFAULT_SWEEP_SHARE,
) -> bool:
    """Whether these :func:`fit_default_thumb_map` settings are the ones of :func:`default_thumb_map`."""
    from emr.human.synthetic import PRESETS

    return (
        (presets is None or list(presets) == list(PRESETS))
        and [int(s) for s in train_seeds] == list(DEFAULT_TRAIN_SEEDS)
        and [int(s) for s in heldout_seeds] == list(DEFAULT_HELDOUT_SEEDS)
        and float(ridge) == DEFAULT_RIDGE
        and [int(s) for s in sweep_seeds] == list(DEFAULT_SWEEP_SEEDS)
        and [int(s) for s in heldout_sweep_seeds] == list(DEFAULT_HELDOUT_SWEEP_SEEDS)
        and float(sweep_share) == DEFAULT_SWEEP_SHARE
    )


def default_thumb_map_path(robot: RobotHand, cache_dir: str | Path | None = None) -> Path:
    """``<cache_dir>/thumb_map_<robot>.npz`` (default ``<CACHE_DIR>/thumb_maps``)."""
    return Path(cache_dir or CACHE_DIR / "thumb_maps") / f"thumb_map_{robot.name}.npz"


def default_thumb_map(
    robot: RobotHand, *, cache: bool = True, cache_dir: str | Path | None = None, rebuild: bool = False
) -> ThumbAffineMap:
    """The Eq. 8 map fitted on the default synthetic data (:func:`fit_default_thumb_map`)."""
    from emr.human.synthetic import PRESETS

    path, key = (
        default_thumb_map_path(robot, cache_dir),
        thumb_map_cache_key(robot, list(PRESETS), DEFAULT_TRAIN_SEEDS, DEFAULT_HELDOUT_SEEDS, DEFAULT_RIDGE),
    )
    if cache and not rebuild and path.is_file():
        try:
            m = ThumbAffineMap.load(path)
            if m.meta.get("cache_key") == key and m.joint_names == thumb_joint_names(robot):
                return m
        except (OSError, ValueError, KeyError):
            pass
    m = fit_default_thumb_map(robot)
    if cache:
        m.save(path)
    return m


__all__ = [
    "DEFAULT_BONE_WEIGHTS",
    "DEFAULT_NORMAL_WEIGHT",
    "DEFAULT_RIDGE",
    "DEFAULT_TRAIN_SEEDS",
    "DEFAULT_HELDOUT_SEEDS",
    "DEFAULT_SWEEP_SEEDS",
    "DEFAULT_HELDOUT_SWEEP_SEEDS",
    "DEFAULT_SWEEP_SHARE",
    "DOMAIN_MARGIN",
    "THUMB_BONES",
    "ThumbAffineMap",
    "ThumbChain",
    "thumb_joint_names",
    "thumb_joint_indices",
    "thumb_features",
    "thumb_features_from_arrays",
    "solve_thumb_lstsq",
    "fit_thumb_map",
    "fit_thumb_map_on_hands",
    "human_thumb_data",
    "angle_error_stats",
    "synthetic_thumb_data",
    "synthetic_thumb_sweeps",
    "thumb_map_cache_key",
    "is_default_fit",
    "fit_default_thumb_map",
    "default_thumb_map_path",
    "default_thumb_map",
]
