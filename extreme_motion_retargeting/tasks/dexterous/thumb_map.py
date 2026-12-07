"""Thumb affine map of the geometric initializer (App. C, Eq. 8).

The thumb admits neither the flexion copy of Eq. 5 nor the abduction of Eq. 6, so its five
robot joints are an affine function of the human thumb geometry expressed in the robot
wrist frame (Eq. 8)::

    theta_thumb = A x + b,
    x = (R^init)^T [e_CMC->MCP, e_MCP->IP, e_IP->TIP, n_thumb] in R^12.

``A [5, 12]`` and ``b [5]`` are fitted once by ridge regression to the per-frame minimizer of
the weighted least squares (App. C)::

    sum_k w_k^2 || e_k(theta) - e^H_k ||^2 + w_n^2 || b(theta) - n^H_thumb ||^2,

over the thumb joints within their limits, with bone weights 0.5, 0.7, 1.0 from base to tip
and pad-normal weight 1.0. ``e_k(theta)`` are the long axes of the robot thumb MC, PP and DP
links and ``b(theta)`` the thumb pad belly axis, all in the robot wrist frame.

Contents:

* :class:`ThumbAffineMap` (Eq. 8) with ``.npz`` / ``.json`` save / load;
* :func:`thumb_features` (the 12-vector x of Eq. 8);
* :func:`solve_thumb_lstsq` (the App. C per-frame least squares, scipy ``least_squares``);
* :func:`fit_thumb_map` (ridge regression);
* :func:`default_thumb_map` / :func:`fit_default_thumb_map` (fit on the synthetic episodes
  of :mod:`extreme_motion_retargeting.human.synthetic` plus random synthetic thumb sweeps, cached under
  ``extreme_motion_retargeting.paths.CACHE_DIR``).

Validity range of the default map. An affine map of unit vectors cannot follow the App. C
minimizer over the whole thumb workspace: fitted on the scripted grasp episodes alone it
reproduces the minimizer closely on held-out episodes but is far off on thumb poses those
episodes do not visit. The default map therefore also
trains on smooth random thumb sweeps of the synthetic hand at a small weight (see
``DEFAULT_SWEEP_SHARE``); it records the training feature box in ``meta`` and
:meth:`ThumbAffineMap.in_domain` flags inputs outside it. For real (MANO) data, refit on
those clips (``scripts/setup/fit_thumb_map.py``, or :func:`fit_thumb_map`) as App. C does.
"""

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
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares

from extreme_motion_retargeting.human.regions import BONES, FINGERS
from extreme_motion_retargeting.paths import CACHE_DIR

if TYPE_CHECKING:  # pragma: no cover - typing only
    from extreme_motion_retargeting.human.hand import HumanHandSequence
    from extreme_motion_retargeting.robots.hand_model import RobotHand

# App. C weights: bone directions 0.5, 0.7, 1.0 from base to tip, pad normal 1.0.
DEFAULT_BONE_WEIGHTS: tuple[float, float, float] = (0.5, 0.7, 1.0)
DEFAULT_NORMAL_WEIGHT: float = 1.0
# ASSUMPTION: ridge strength of the Eq. 8 fit (the paper gives none). The objective is
# (1/T) sum_t ||A x_t + b - theta_t||^2 + ridge ||A||_F^2 (b is not penalized). The synthetic
# thumb features span a narrow range (their per-component variance is ~1e-3), so the ridge
# must stay small; 1e-6 keeps a little shrinkage against rank deficiency of the strongly
# correlated unit-vector features.
DEFAULT_RIDGE: float = 1e-6
# ASSUMPTION: default synthetic training set of the Eq. 8 fit. App. C fits on 720 frames of
# 20 video clips; we use all 4 presets x 5 seeds = 20 synthetic clips (1800 frames) and
# hold out 2 further seeds per preset (8 clips, 720 frames) to report the held-out error.
DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_HELDOUT_SEEDS: tuple[int, ...] = (5, 6)
# ASSUMPTION: the scripted episodes visit a narrow part of the thumb workspace (e.g. the
# minimizer's CMC_FE spans only [-10, -1] deg of [-10, 110] deg), so the default fit adds
# smooth random sweeps of the synthetic thumb (SWEEP_RANGES_DEG, 90-frame clips through 7
# random keyframes) and gives them DEFAULT_SWEEP_SHARE of the total sample weight. The share
# trades in-distribution precision for coverage; 0.05 keeps the held-out episode error below
# App. C's half degree.
DEFAULT_SWEEP_SEEDS: tuple[int, ...] = tuple(range(8))
DEFAULT_HELDOUT_SWEEP_SEEDS: tuple[int, ...] = (100, 101, 102, 103)
DEFAULT_SWEEP_SHARE: float = 0.05
# ASSUMPTION: joint ranges (deg) of the synthetic thumb sweeps, in extreme_motion_retargeting.human.synthetic's
# thumb columns (cmc_flex, cmc_abd, mcp_flex, ip_flex): the presets' own thumb keyframes
# (cmc_flex -30..40, cmc_abd 0..40, mcp 0..60, ip 0..60) widened by 5-15 deg.
SWEEP_RANGES_DEG: tuple[tuple[float, float], ...] = ((-40.0, 40.0), (-15.0, 45.0), (-5.0, 70.0), (-5.0, 70.0))
SWEEP_FRAMES: int = 90
SWEEP_KEYFRAMES: int = 7
# Margin (in feature units, unit-vector components) of ThumbAffineMap.in_domain.
DOMAIN_MARGIN: float = 0.05
# ASSUMPTION: number of starts of the first-frame least squares (and of re-solves, below):
# the rest pose, the mid-range pose and seeded uniform samples within the joint limits.
DEFAULT_RESTARTS: int = 8
# ASSUMPTION: a warm-started frame whose cost (0.5 * sum of squared residuals) rises by more
# than this value over the previous frame's cost is re-solved from the multi-start set as
# well (a jump detector: 0.02 is about a 12 deg misfit of the tip bone). It catches a warm
# start trapped in a worse basin after a fast move. On the synthetic episodes the minimum
# cost itself is 0.01-0.04 (the human and robot thumbs differ), so an absolute threshold
# would restart every frame; warm-started and multi-start minimizers agreed to < 1e-3 deg.
DEFAULT_RESTART_COST: float = 0.02

THUMB = FINGERS[0]
# Human thumb bones of Eq. 8, base to tip: CMC->MCP, MCP->IP, IP->TIP (BONES 1, 2, 3).
THUMB_BONES: tuple[int, int, int] = (1, 2, 3)
assert [BONES[b] for b in THUMB_BONES] == [(1, 2), (2, 3), (3, 4)]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def thumb_joint_names(robot: "RobotHand") -> list[str]:
    """The robot's thumb joints in the robot's actuated (``theta``) order."""
    return [robot.joint_names[i] for i in sorted(robot.finger_joint_index[THUMB])]


def thumb_joint_indices(robot: "RobotHand") -> np.ndarray:
    """``theta`` indices of :func:`thumb_joint_names`."""
    return np.asarray(sorted(robot.finger_joint_index[THUMB]), dtype=np.int64)


# --------------------------------------------------------------------------- Eq. 8 map


@dataclass(eq=False)
class ThumbAffineMap:
    """``theta_thumb = A x + b`` of Eq. 8.

    Attributes:
        A: ``[5, 12]``; b: ``[5]`` (radians).
        joint_names: the 5 robot thumb joints (rows of ``A``) in the robot's actuated order.
        meta: JSON-serializable fit information (robot, data, errors, cache key).
    """

    A: np.ndarray
    b: np.ndarray
    joint_names: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.b = np.asarray(self.b, dtype=np.float64)
        self.joint_names = [str(n) for n in self.joint_names]
        n = len(self.joint_names)
        if self.A.shape != (n, 12) or self.b.shape != (n,):
            raise ValueError(f"A must be [{n}, 12] and b [{n}], got {self.A.shape} and {self.b.shape}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Eq. 8: ``x[..., 12] -> theta[..., 5]`` (not clipped to the joint limits)."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != 12:
            raise ValueError(f"x must be [..., 12], got {x.shape}")
        return x @ self.A.T + self.b

    def in_domain(self, x: np.ndarray, margin: float = DOMAIN_MARGIN) -> np.ndarray:
        """``bool[...]``: whether ``x[..., 12]`` lies in the training feature box (+ ``margin``).

        Uses ``meta["x_min"]`` / ``meta["x_max"]`` (written by :func:`fit_thumb_map`); a map
        without them (e.g. built by hand) treats every input as in domain.
        """
        x = np.asarray(x, dtype=np.float64)
        if "x_min" not in self.meta or "x_max" not in self.meta:
            return np.ones(x.shape[:-1], dtype=bool)
        lo = np.asarray(self.meta["x_min"], np.float64) - margin
        hi = np.asarray(self.meta["x_max"], np.float64) + margin
        return np.all((x >= lo) & (x <= hi), axis=-1)

    def to_json_dict(self) -> dict[str, Any]:
        """``{"A", "b", "joint_names", "meta"}`` with plain lists (float64 values round-trip exactly)."""
        return {"A": self.A.tolist(), "b": self.b.tolist(), "joint_names": list(self.joint_names),
                "meta": self.meta}

    def save(self, path: str | Path) -> Path:
        """Write an ``.npz`` (suffix added if missing) or, for a ``.json`` path, a JSON file
        (:meth:`to_json_dict`), atomically; returns the path."""
        path = Path(path)
        if path.suffix not in (".npz", ".json"):
            path = path.with_name(path.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.to_json_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            return path
        arrays = {
            "A": self.A,
            "b": self.b,
            "joint_names": np.asarray(self.joint_names, dtype=str),
            "meta": np.asarray(json.dumps(self.meta, sort_keys=True)),
        }
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ThumbAffineMap":
        """Read a map written by :meth:`save`: ``.json`` or ``.npz`` (the ``.npz`` suffix may be omitted)."""
        path = Path(path)
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(A=np.asarray(data["A"], np.float64), b=np.asarray(data["b"], np.float64),
                       joint_names=[str(n) for n in data["joint_names"]], meta=dict(data.get("meta", {})))
        if not path.is_file() and path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        with np.load(path, allow_pickle=False) as data:
            return cls(
                A=data["A"],
                b=data["b"],
                joint_names=[str(n) for n in data["joint_names"]],
                meta=json.loads(str(data["meta"])),
            )


# --------------------------------------------------------------------------- features


def thumb_features_from_arrays(bones: np.ndarray, pad_normal: np.ndarray, R_init: np.ndarray) -> np.ndarray:
    """Eq. 8 features from raw arrays.

    Args:
        bones: ``[T, 3, 3]`` unit human thumb bone directions (CMC->MCP, MCP->IP, IP->TIP).
        pad_normal: ``[T, 3]`` human thumb pad normal n^H.
        R_init: ``[T, 3, 3]`` wrist rotation of Eq. 7.

    Returns:
        ``x[T, 12] = R_init^T [e_1, e_2, e_3, n]`` (each vector expressed in the robot wrist
        frame), concatenated in that order.
    """
    v = np.concatenate([np.asarray(bones, np.float64), np.asarray(pad_normal, np.float64)[:, None]], axis=1)
    local = np.einsum("tji,tkj->tki", np.asarray(R_init, np.float64), v)  # R^T v
    return local.reshape(len(local), 12)


def thumb_features(hand: "HumanHandSequence", R_init: np.ndarray) -> np.ndarray:
    """``x[T, 12] = R_init^T [e_CMC->MCP, e_MCP->IP, e_IP->TIP, n_thumb]`` of Eq. 8.

    ``n_thumb`` is ``hand.pad_normal`` of the thumb (the pad normal of Eq. 10).
    """
    bones = hand.bone_directions()[:, list(THUMB_BONES)]
    normal = hand.pad_normals()[:, FINGERS.index(THUMB)]
    return thumb_features_from_arrays(bones, normal, R_init)


# --------------------------------------------------------------------------- robot thumb chain


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about unit ``axis``."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


class ThumbChain:
    """Rotation-only forward kinematics of the robot thumb (numpy, float64).

    Evaluates, in the robot wrist (URDF base) frame, the link directions ``e_k(theta)`` of
    the thumb proximal / middle / distal links (their ``long_axis_local``, the e_l of Eq. 10)
    and the thumb pad belly axis ``b(theta)`` (``belly_local``), plus their analytic
    Jacobians with respect to the 5 thumb joints. Only rotations matter for directions,
    so translations are ignored. Joints on the path that are not thumb joints are held at 0; a
    mimic or coupled follower turns with its thumb source (RP Hand: the IP follows the MCP).
    """

    def __init__(self, robot: "RobotHand") -> None:
        kin = robot.kinematics
        self.joint_names = thumb_joint_names(robot)
        var = {name: k for k, name in enumerate(self.joint_names)}
        by_child = {j.child: j for j in kin.joints}
        spec = robot.config.fingers[THUMB]
        self.links = [spec.segment_links[s] for s in ("proximal", "middle", "distal")]
        # Joint path root -> distal link (the three links lie on one chain).
        path, link = [], self.links[-1]
        while link in by_child:
            j = by_child[link]
            path.append(j)
            link = j.parent
        path.reverse()
        # (origin rotation, axis, thumb variable, polynomial): the joint turns by
        # sum_k coef[k] theta[variable]**k (RobotHand.joint_coupling; (0, 1) for an actuated joint,
        # a mimic or coupled follower moves with its source).
        self._steps: list[tuple[np.ndarray, np.ndarray | None, int | None, np.ndarray]] = []
        self._link_step: dict[str, int] = {}
        for j in path:
            axis = None
            k = None
            coef = np.asarray([0.0, 1.0])
            if j.type in ("revolute", "continuous"):
                axis = np.asarray(j.axis, np.float64)
                col, c = robot.joint_coupling[j.name]
                coef = np.asarray(c, np.float64)
                k = var.get(robot.joint_names[col])
                if k is None:
                    # ASSUMPTION: a non-thumb actuated joint on the thumb path is held at 0.
                    axis = None
            self._steps.append((np.asarray(j.origin, np.float64)[:3, :3], axis, k, coef))
            self._link_step[j.child] = len(self._steps)
        missing = [l for l in self.links if l not in self._link_step and l != kin.root_link]
        if missing:
            raise ValueError(f"thumb links {missing} are not on one chain")
        la = robot.long_axis_local.detach().cpu().double().numpy()
        belly = robot.belly_local.detach().cpu().double().numpy()
        self._local = [la[robot.pad_index[l]] for l in self.links] + [belly[FINGERS.index(THUMB)]]
        self._owner = [*self.links, self.links[-1]]
        self.lower = robot.q_lower.detach().cpu().double().numpy()[thumb_joint_indices(robot)]
        self.upper = robot.q_upper.detach().cpu().double().numpy()[thumb_joint_indices(robot)]

    def directions(self, theta: np.ndarray, jacobian: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """``(d[4, 3], J[4, 3, 5])`` for one configuration ``theta[5]``.

        ``d`` = (e_MC, e_PP, e_DP, b) in the wrist frame; ``J[i, :, j] = dd_i / dtheta_j``.
        """
        theta = np.asarray(theta, np.float64)
        R = np.eye(3)
        rot_at: dict[int, np.ndarray] = {0: R}
        axes: list[tuple[int, int, np.ndarray, float]] = []  # (step, joint, world axis, d angle / d theta)
        poly = np.polynomial.polynomial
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
            stop = self._link_step[l]
            for s, k, w, slope in axes:
                if s <= stop:
                    J[i, :, k] += slope * np.cross(w, d[i])  # a follower adds to its source's column
        return d, J


# --------------------------------------------------------------------------- App. C least squares


def _solve_one(
    chain: ThumbChain, target: np.ndarray, w: np.ndarray, starts: Sequence[np.ndarray]
) -> tuple[np.ndarray, float]:
    """Best of the bounded least-squares solves from ``starts`` -> ``(theta, cost)``."""

    def fun(th: np.ndarray) -> np.ndarray:
        d, _ = chain.directions(th)
        return (w[:, None] * (d - target)).ravel()

    def jac(th: np.ndarray) -> np.ndarray:
        _, J = chain.directions(th, jacobian=True)
        return (w[:, None, None] * J).reshape(12, -1)

    best, best_cost = None, np.inf
    for x0 in starts:
        x0 = np.clip(x0, chain.lower, chain.upper)
        res = least_squares(fun, x0, jac=jac, bounds=(chain.lower, chain.upper), method="trf", x_scale=1.0,
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
        if res.cost < best_cost - 1e-15:
            best, best_cost = res.x, float(res.cost)
    assert best is not None
    return np.clip(best, chain.lower, chain.upper), best_cost


def _multi_starts(chain: ThumbChain, restarts: int, seed: int) -> list[np.ndarray]:
    lo, hi = chain.lower, chain.upper
    starts = [np.clip(np.zeros_like(lo), lo, hi), 0.5 * (lo + hi)]
    rng = np.random.default_rng(seed)
    starts += [rng.uniform(lo, hi) for _ in range(max(0, restarts - 2))]
    return starts[: max(1, restarts)]


def solve_thumb_lstsq(
    robot: "RobotHand",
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
    """Per-frame weighted least squares of App. C over the thumb joints within limits.

    Minimizes ``sum_k w_k^2 ||e_k(theta) - x_k||^2 + w_n^2 ||b(theta) - x_n||^2`` per frame
    with ``scipy.optimize.least_squares`` (trf, box bounds = joint limits, analytic
    Jacobian), where ``x = [x_1, x_2, x_3, x_n]`` are the Eq. 8 features (human thumb bones
    and pad normal in the robot wrist frame) and ``e_k``, ``b`` the robot thumb MC / PP / DP
    link directions and pad belly axis in the wrist frame.

    The first frame (or ``theta0`` if given, plus the multi-start set) is solved from
    ``restarts`` starts; later frames are warm-started from the previous solution and re-solved
    from the multi-start set only when the warm-started cost exceeds the previous frame's
    cost by more than ``restart_cost``.

    Args:
        robot: the robot hand.
        x: ``[T, 12]`` (or ``[12]``) features of :func:`thumb_features`.
        weights: bone weights base to tip (App. C: 0.5, 0.7, 1.0).
        w_n: pad-normal weight (App. C: 1.0).

    Returns:
        ``theta[T, 5]`` in the order of :func:`thumb_joint_names` (and the per-frame costs
        ``0.5 * sum r^2`` if ``return_cost``).
    """
    x = np.asarray(x, np.float64)
    single = x.ndim == 1
    x = x.reshape(-1, 12)
    chain = ThumbChain(robot)
    w = np.asarray([*weights, w_n], np.float64)
    if w.shape != (4,):
        raise ValueError("need three bone weights and one normal weight")
    starts = _multi_starts(chain, restarts, seed)
    out = np.zeros((len(x), len(chain.joint_names)))
    costs = np.zeros(len(x))
    prev, prev_cost = None, np.inf
    for t in range(len(x)):
        target = x[t].reshape(4, 3)
        if prev is None:
            first = [] if theta0 is None else [np.asarray(theta0, np.float64)]
            th, c = _solve_one(chain, target, w, first + starts)
        else:
            th, c = _solve_one(chain, target, w, [prev])
            if c > prev_cost + restart_cost:
                th2, c2 = _solve_one(chain, target, w, starts)
                if c2 < c:
                    th, c = th2, c2
        out[t], costs[t], prev, prev_cost = th, c, th, c
    if single:
        out, costs = out[0], costs[0]
    return (out, costs) if return_cost else out


# --------------------------------------------------------------------------- ridge fit


def fit_thumb_map(
    robot: "RobotHand",
    x: np.ndarray,
    theta: np.ndarray,
    ridge: float = DEFAULT_RIDGE,
    meta: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
) -> ThumbAffineMap:
    """Ridge regression of Eq. 8: ``argmin sum_t w_t ||A x_t + b - theta_t||^2 + ridge ||A||^2``.

    ``w_t`` are the ``sample_weight`` normalized to sum to 1 (uniform ``1/T`` by default).
    ``b`` is not penalized (the features are centred before the solve). ``theta`` are the
    App. C least-squares minimizers (:func:`solve_thumb_lstsq`) in the order of
    :func:`thumb_joint_names`. ``meta`` gets the training feature box ``x_min`` / ``x_max``
    (for :meth:`ThumbAffineMap.in_domain`), the target range ``theta_min`` / ``theta_max`` and
    the (unweighted) training error.
    """
    x = np.asarray(x, np.float64).reshape(-1, 12)
    theta = np.asarray(theta, np.float64).reshape(len(x), -1)
    names = thumb_joint_names(robot)
    if theta.shape[1] != len(names):
        raise ValueError(f"theta must have {len(names)} columns")
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    T = len(x)
    w = np.full(T, 1.0 / T) if sample_weight is None else np.asarray(sample_weight, np.float64).reshape(T)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("sample_weight must be non-negative with a positive sum")
    w = w / w.sum()
    mx, mt = w @ x, w @ theta
    xc, tc = x - mx, theta - mt
    G = (xc * w[:, None]).T @ xc + ridge * np.eye(12)
    A = np.linalg.lstsq(G, (xc * w[:, None]).T @ tc, rcond=None)[0].T  # [5, 12]
    b = mt - A @ mx
    info = {
        "robot": robot.name,
        "ridge": float(ridge),
        "num_frames": int(T),
        "x_min": x.min(axis=0).tolist(),
        "x_max": x.max(axis=0).tolist(),
        "theta_min": theta.min(axis=0).tolist(),
        "theta_max": theta.max(axis=0).tolist(),
    }
    info.update(meta or {})
    m = ThumbAffineMap(A, b, names, info)
    pred = np.clip(m(x), _limits(robot)[0], _limits(robot)[1])
    m.meta.setdefault("train_error_deg", angle_error_stats(pred, theta))
    return m


def human_thumb_data(
    robot: "RobotHand",
    hands: Sequence["HumanHandSequence"],
    frames_per_clip: int = 36,
    weights: Sequence[float] = DEFAULT_BONE_WEIGHTS,
    w_n: float = DEFAULT_NORMAL_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eq. 8 features and App. C least-squares targets on recorded human hands.

    App. C (l.1472) fits the map "by ridge regression over 720 frames of 20 video clips":
    ``frames_per_clip`` evenly spaced frames are taken from every clip (36 x 20 = 720), the
    features use the Eq. 7 wrist rotation of each frame, and the targets are the per-frame
    minimizers of :func:`solve_thumb_lstsq` (solved over the selected frames in order, so each
    frame is warm-started from the previous selected one).

    Returns:
        ``x[M, 12]``, ``theta[M, 5]`` and ``clip[M]`` (index into ``hands``).
    """
    from extreme_motion_retargeting.tasks.dexterous.init import wrist_rotation

    if frames_per_clip < 1:
        raise ValueError("frames_per_clip must be >= 1")
    W_R = robot.rest_palm_frame().detach().cpu().double().numpy()
    xs, ts, ids = [], [], []
    for k, hand in enumerate(hands):
        n = min(int(frames_per_clip), hand.num_frames)
        idx = np.unique(np.linspace(0, hand.num_frames - 1, n).round().astype(np.int64))
        sub = dataclasses.replace(
            hand, keypoints=hand.keypoints[idx], vertices=hand.vertices[idx], vertex_normals=hand.vertex_normals[idx]
        )
        x = thumb_features(sub, wrist_rotation(sub, W_R))
        xs.append(x)
        ts.append(solve_thumb_lstsq(robot, x, weights, w_n))
        ids.append(np.full(len(idx), k, dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(ids)


def fit_thumb_map_on_hands(
    robot: "RobotHand",
    hands: Sequence["HumanHandSequence"],
    clip_ids: Sequence[str],
    *,
    frames_per_clip: int = 36,
    heldout: int = 4,
    ridge: float = DEFAULT_RIDGE,
    meta: dict[str, Any] | None = None,
) -> ThumbAffineMap:
    """Fit Eq. 8 on recorded human clips the App. C way (:func:`human_thumb_data`).

    ``heldout`` evenly spaced clips are first left out to measure the held-out error of the
    fit protocol (``meta["heldout_error_deg"]``, clipped map vs the App. C minimizer); the
    returned map is then refitted on all clips. ``clip_ids`` (e.g. relative GRAB paths) are
    stored in ``meta["train_clips"]``.
    """
    if len(clip_ids) != len(hands):
        raise ValueError("one clip id per hand")
    start = time.perf_counter()
    x, theta, cl = human_thumb_data(robot, hands, frames_per_clip)
    info: dict[str, Any] = {
        "source": "human_clips",
        "train_clips": [str(c) for c in clip_ids],
        "frames_per_clip": int(frames_per_clip),
        "weights": [*DEFAULT_BONE_WEIGHTS, DEFAULT_NORMAL_WEIGHT],
    }
    info.update(meta or {})
    lo, hi = _limits(robot)
    held_ids: list[int] = []
    if 0 < heldout < len(hands):
        held_ids = sorted(set(np.linspace(0, len(hands) - 1, heldout).round().astype(int).tolist()))
        held = np.isin(cl, held_ids)
        m_cv = fit_thumb_map(robot, x[~held], theta[~held], ridge=ridge)
        info["heldout_clips"] = [str(clip_ids[i]) for i in held_ids]
        info["heldout_frames"] = int(held.sum())
        info["heldout_error_deg"] = angle_error_stats(np.clip(m_cv(x[held]), lo, hi), theta[held])
    m = fit_thumb_map(robot, x, theta, ridge=ridge, meta=info)
    m.meta["fit_seconds"] = float(time.perf_counter() - start)
    return m


def _limits(robot: "RobotHand") -> tuple[np.ndarray, np.ndarray]:
    idx = thumb_joint_indices(robot)
    return (
        robot.q_lower.detach().cpu().double().numpy()[idx],
        robot.q_upper.detach().cpu().double().numpy()[idx],
    )


def angle_error_stats(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Absolute joint-angle error statistics in degrees.

    ``mean`` / ``median`` / ``p95`` / ``max`` are over all joints and frames (the per-joint
    absolute error); ``frame_max_mean`` / ``frame_max_p95`` are over frames of the largest
    joint error of each frame. ASSUMPTION: App. C's "reproduces that minimizer to within half
    a degree" is read as ``mean`` < 0.5 deg (the paper names no statistic); the other
    statistics are recorded so that the tail is visible (frames whose minimizer sits on a
    joint limit, e.g. CMC_FE at -10 deg, exceed half a degree).
    """
    err = np.degrees(np.abs(np.asarray(pred) - np.asarray(ref)))
    frame_max = err.reshape(-1, err.shape[-1]).max(axis=-1)
    return {
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "p95": float(np.percentile(err, 95)),
        "max": float(err.max()),
        "frame_max_mean": float(frame_max.mean()),
        "frame_max_p95": float(np.percentile(frame_max, 95)),
    }


# --------------------------------------------------------------------------- default (synthetic) map


def synthetic_thumb_data(
    robot: "RobotHand", presets: Sequence[str], seeds: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eq. 8 features and App. C least-squares targets on synthetic episodes.

    Returns ``(x[T, 12], theta[T, 5], clip_ids)``; each episode is solved as one clip
    (warm start along the clip). ``R_init`` is Eq. 7 from the episode keypoints.
    """
    from extreme_motion_retargeting.human.synthetic import make_episode
    from extreme_motion_retargeting.tasks.dexterous.init import wrist_rotation

    xs, ths, ids = [], [], []
    W_R = robot.rest_palm_frame().detach().cpu().double().numpy()
    for preset in presets:
        for seed in seeds:
            hand = make_episode(preset, seed=int(seed)).hand
            R_init = wrist_rotation(hand, W_R)
            x = thumb_features(hand, R_init)
            xs.append(x), ths.append(solve_thumb_lstsq(robot, x)), ids.append(f"{preset}/{seed}")
    return np.concatenate(xs), np.concatenate(ths), ids


def synthetic_thumb_sweeps(
    robot: "RobotHand",
    seeds: Sequence[int],
    *,
    frames: int = SWEEP_FRAMES,
    keyframes: int = SWEEP_KEYFRAMES,
    ranges_deg: Sequence[tuple[float, float]] = SWEEP_RANGES_DEG,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eq. 8 features and App. C targets on random smooth thumb sweeps of the synthetic hand.

    Each seed is one clip of ``frames`` frames through ``keyframes`` thumb poses drawn
    uniformly from ``ranges_deg`` (the synthetic thumb columns cmc_flex, cmc_abd, mcp_flex,
    ip_flex), smoothstep-interpolated; the other fingers stay at rest (they do not enter
    ``x``). Solved as one clip (warm start along the clip). Returns ``(x, theta, clip_ids)``.
    """
    from extreme_motion_retargeting.human.synthetic import build_hand
    from extreme_motion_retargeting.tasks.dexterous.init import wrist_rotation

    hand_model = build_hand()
    W_R = robot.rest_palm_frame().detach().cpu().double().numpy()
    lo, hi = np.radians(np.asarray(ranges_deg, np.float64)).T
    xs, ths, ids = [], [], []
    for seed in seeds:
        rng = np.random.default_rng([7919, int(seed)])
        keys = rng.uniform(lo, hi, size=(keyframes, len(lo)))
        u = np.linspace(0.0, keyframes - 1, frames)
        i = np.minimum(np.floor(u).astype(int), keyframes - 2)
        s = u - i
        s = s * s * (3.0 - 2.0 * s)
        theta = np.zeros((frames, len(FINGERS), 4))
        theta[:, FINGERS.index(THUMB)] = keys[i] * (1.0 - s)[:, None] + keys[i + 1] * s[:, None]
        hand = hand_model.sequence(theta, np.repeat(np.eye(4)[None], frames, axis=0), meta={})
        x = thumb_features(hand, wrist_rotation(hand, W_R))
        xs.append(x), ths.append(solve_thumb_lstsq(robot, x)), ids.append(f"sweep/{seed}")
    return np.concatenate(xs), np.concatenate(ths), ids


def thumb_map_cache_key(
    robot: "RobotHand",
    presets: Sequence[str],
    train_seeds: Sequence[int],
    heldout_seeds: Sequence[int],
    ridge: float,
    sweep_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    heldout_sweep_seeds: Sequence[int] = DEFAULT_HELDOUT_SWEEP_SEEDS,
    sweep_share: float = DEFAULT_SWEEP_SHARE,
) -> str:
    """Hash of everything :func:`fit_default_thumb_map` depends on.

    Covers the robot thumb geometry (joint origins, axes, limits of the whole tree, thumb
    link long axes and belly axis, rest palm keypoints), the source of the synthetic
    generator and of the human hand helpers, this module and the initializer (Eq. 7 is
    used for x), and the fit settings.
    """
    import extreme_motion_retargeting.human.hand as hand_module
    import extreme_motion_retargeting.human.synthetic as synthetic_module
    import extreme_motion_retargeting.tasks.dexterous.init as init_module

    h = hashlib.sha256()
    for j in robot.kinematics.joints:
        h.update(f"{j.name}|{j.type}|{j.parent}|{j.child}|{j.lower!r}|{j.upper!r}".encode())
        h.update(np.asarray(j.origin, np.float64).tobytes())
        h.update(np.asarray(j.axis, np.float64).tobytes())
    # Rounded to 1e-6 so that float32 and float64 RobotHand instances share one key.
    for buf in (robot.long_axis_local, robot.belly_local, robot.palm_keypoints_rest):
        h.update((buf.detach().cpu().double().numpy().round(6) + 0.0).tobytes())
    for module in (synthetic_module, hand_module, init_module):
        h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    settings = [
        list(presets),
        [int(s) for s in train_seeds],
        [int(s) for s in heldout_seeds],
        float(ridge),
        [int(s) for s in sweep_seeds],
        [int(s) for s in heldout_sweep_seeds],
        float(sweep_share),
    ]
    h.update(json.dumps(settings).encode())
    return h.hexdigest()[:16]


def fit_default_thumb_map(
    robot: "RobotHand",
    *,
    presets: Sequence[str] | None = None,
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    heldout_seeds: Sequence[int] = DEFAULT_HELDOUT_SEEDS,
    ridge: float = DEFAULT_RIDGE,
    sweep_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    heldout_sweep_seeds: Sequence[int] = DEFAULT_HELDOUT_SWEEP_SEEDS,
    sweep_share: float = DEFAULT_SWEEP_SHARE,
) -> ThumbAffineMap:
    """Fit Eq. 8 on synthetic episodes (+ thumb sweeps) and record errors in ``meta``.

    The episode frames share ``1 - sweep_share`` and the sweep frames ``sweep_share`` of the
    sample weight (``sweep_share`` is ignored without sweep seeds). ``meta`` holds the clip
    ids, frame counts, the cache key, the training feature box and the error statistics
    (:func:`angle_error_stats`, degrees) of the clipped map against the App. C minimizer: on
    the training frames (``train_error_deg``), the held-out episode seeds
    (``heldout_error_deg``, also ``heldout_error_raw_deg`` before clipping to the joint
    limits) and the held-out sweeps (``heldout_sweep_error_deg``).
    """
    from extreme_motion_retargeting.human.synthetic import PRESETS

    if not 0.0 <= sweep_share < 1.0:
        raise ValueError("sweep_share must be in [0, 1)")
    presets = list(PRESETS) if presets is None else list(presets)
    start = time.perf_counter()
    x, theta, ids = synthetic_thumb_data(robot, presets, train_seeds)
    weight = np.full(len(x), 1.0 / len(x))
    sweep_ids: list[str] = []
    if len(sweep_seeds) and sweep_share > 0.0:
        xs, ts, sweep_ids = synthetic_thumb_sweeps(robot, sweep_seeds)
        weight = np.concatenate([(1.0 - sweep_share) * weight, np.full(len(xs), sweep_share / len(xs))])
        x, theta = np.concatenate([x, xs]), np.concatenate([theta, ts])
    meta: dict[str, Any] = {
        "source": "extreme_motion_retargeting.human.synthetic",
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
    m = fit_thumb_map(robot, x, theta, ridge=ridge, meta=meta, sample_weight=weight)
    lo, hi = _limits(robot)
    if len(heldout_seeds):
        xh, th, ids_h = synthetic_thumb_data(robot, presets, heldout_seeds)
        raw = m(xh)
        m.meta["heldout_clips"] = ids_h
        m.meta["heldout_frames"] = int(len(xh))
        m.meta["heldout_error_deg"] = angle_error_stats(np.clip(raw, lo, hi), th)
        m.meta["heldout_error_raw_deg"] = angle_error_stats(raw, th)
    if len(heldout_sweep_seeds):
        xh, th, ids_h = synthetic_thumb_sweeps(robot, heldout_sweep_seeds)
        m.meta["heldout_sweep_clips"] = ids_h
        m.meta["heldout_sweep_error_deg"] = angle_error_stats(np.clip(m(xh), lo, hi), th)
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
    from extreme_motion_retargeting.human.synthetic import PRESETS

    return (
        (presets is None or list(presets) == list(PRESETS))
        and [int(s) for s in train_seeds] == list(DEFAULT_TRAIN_SEEDS)
        and [int(s) for s in heldout_seeds] == list(DEFAULT_HELDOUT_SEEDS)
        and float(ridge) == DEFAULT_RIDGE
        and [int(s) for s in sweep_seeds] == list(DEFAULT_SWEEP_SEEDS)
        and [int(s) for s in heldout_sweep_seeds] == list(DEFAULT_HELDOUT_SWEEP_SEEDS)
        and float(sweep_share) == DEFAULT_SWEEP_SHARE
    )


def default_thumb_map_path(robot: "RobotHand", cache_dir: str | Path | None = None) -> Path:
    """``<cache_dir>/thumb_map_<robot>.npz`` (default ``<CACHE_DIR>/thumb_maps``)."""
    return Path(cache_dir or CACHE_DIR / "thumb_maps") / f"thumb_map_{robot.name}.npz"


def default_thumb_map(
    robot: "RobotHand", *, cache: bool = True, cache_dir: str | Path | None = None, rebuild: bool = False
) -> ThumbAffineMap:
    """The Eq. 8 map fitted on the default synthetic data (:func:`fit_default_thumb_map`).

    With ``cache``, the map is read from / written to ``thumb_map_<robot>.npz`` under the
    cache directory; a cached file is reused only if its ``meta["cache_key"]`` equals
    :func:`thumb_map_cache_key` for the current robot geometry, generator source and
    fit settings, otherwise it is refitted and overwritten.
    """
    from extreme_motion_retargeting.human.synthetic import PRESETS

    path = default_thumb_map_path(robot, cache_dir)
    key = thumb_map_cache_key(robot, list(PRESETS), DEFAULT_TRAIN_SEEDS, DEFAULT_HELDOUT_SEEDS, DEFAULT_RIDGE)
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
