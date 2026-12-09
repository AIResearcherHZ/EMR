"""Strictly causal streaming filters for positions, SO(3) orientations, poses, and joints."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.teleop.types import Pose, normalize_quat_wxyz


def _alpha_xp(fc: Any, dt: Any) -> Any:
    r = 2.0 * math.pi * fc * dt
    return r / (1.0 + r)


def _check_pos(name: str, val: float) -> None:
    if not (0.0 < val < math.inf):
        raise ValueError(f"{name} must be finite and > 0, got {val}")


def _check_deadzone(deadzone: tuple[float, float] | None, name: str) -> tuple[float, float] | None:
    if deadzone is None:
        return None
    inner = float(deadzone[0])
    outer = float(deadzone[1])
    if not (0.0 <= inner < outer < math.inf):
        raise ValueError(f"{name} must be (inner, outer) with 0 <= inner < outer < inf, got {deadzone}")
    return inner, outer


def _check_arr(x: Any, ref: np.ndarray | None = None, *, min_ndim: int = 0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < min_ndim or not np.all(np.isfinite(arr)) or (ref is not None and arr.shape != ref.shape):
        raise ValueError("input array must be finite with valid shape")
    return arr


def lowpass_alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Discrete first-order RC smoothing factor in (0, 1) from cutoff frequency (Hz) and step dt (s)."""
    _check_pos("dt", dt)
    fc = _check_arr(cutoff_hz)
    if np.any(fc <= 0.0):
        raise ValueError("cutoff_hz must be finite and > 0")
    a = _alpha_xp(fc, dt)
    return float(a) if np.ndim(cutoff_hz) == 0 else a


def quat_conj_xp(q: Any, xp: Any = np) -> Any:
    return xp.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_mul_xp(a: Any, b: Any, xp: Any = np) -> Any:
    aw = a[..., 0]
    ax = a[..., 1]
    ay = a[..., 2]
    az = a[..., 3]
    bw = b[..., 0]
    bx = b[..., 1]
    by = b[..., 2]
    bz = b[..., 3]
    return xp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_exp_xp(rotvec: Any, xp: Any = np) -> Any:
    th2 = xp.sum(rotvec * rotvec, axis=-1, keepdims=True)
    sm = th2 < 1e-12
    th = xp.sqrt(xp.where(sm, 1.0, th2))
    return xp.concatenate(
        [
            xp.where(sm, 1.0 - th2 / 8.0, xp.cos(0.5 * th)),
            xp.where(sm, 0.5 - th2 / 48.0, xp.sin(0.5 * th) / th) * rotvec,
        ],
        axis=-1,
    )


def quat_log_xp(q: Any, xp: Any = np) -> Any:
    qp = q * xp.where(q[..., :1] < 0.0, -1.0, 1.0)
    v = qp[..., 1:]
    s2 = xp.sum(v * v, axis=-1, keepdims=True)
    sm = s2 < 1e-16
    s = xp.sqrt(xp.where(sm, 1.0, s2))
    w = xp.clip(qp[..., :1], -1.0, 1.0)
    return xp.where(sm, 2.0 / xp.maximum(w, 0.5), 2.0 * xp.arctan2(s, w) / s) * v


def quat_norm_xp(q: Any, xp: Any = np) -> Any:
    return q / xp.maximum(xp.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def quat_slerp_xp(q0: Any, q1: Any, alpha: Any, xp: Any = np) -> Any:
    delta = quat_log_xp(
        quat_mul_xp(quat_conj_xp(q0, xp), xp.where(xp.sum(q0 * q1, axis=-1, keepdims=True) < 0.0, -q1, q1), xp), xp
    )
    a = xp.asarray(alpha, dtype=q0.dtype)
    qn = quat_norm_xp(quat_mul_xp(q0, quat_exp_xp((a[..., None] if a.ndim < delta.ndim else a) * delta, xp), xp), xp)
    return qn * xp.where(xp.sum(q0 * qn, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)


def quat_slerp_step(q_prev: np.ndarray, q_target: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Geodesic step along SO(3) from q_prev toward q_target by fraction alpha in [0, 1], preserving hemisphere."""
    return quat_slerp_xp(normalize_quat_wxyz(q_prev), normalize_quat_wxyz(q_target), alpha, np)


def soft_deadzone_gain(dist: Any, inner: float, outer: float, xp: Any = np) -> Any:
    """Fraction in [0, 1] of a deviation ``dist`` an output follows: 0 up to ``inner``, 1 from ``outer`` on,
    smoothstep between, so ``dist * gain`` rises monotonically and a held output never lags more than ``outer``."""
    u = xp.clip((xp.asarray(dist, dtype=np.float64) - inner) / (outer - inner), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _so3_dz_xp(q_out: Any, q_filt: Any, dz: tuple[float, float], xp: Any) -> Any:
    dot = xp.sum(q_out * q_filt, axis=-1, keepdims=True)
    g = soft_deadzone_gain(2.0 * xp.arccos(xp.clip(xp.abs(dot[..., 0]), 0.0, 1.0)), *dz, xp)
    return xp.where(
        g[..., None] > 0.0,
        xp.where(g[..., None] < 1.0, quat_slerp_xp(q_out, q_filt, g, xp), xp.where(dot < 0.0, -q_filt, q_filt)),
        q_out,
    )


def rot_gate_step_xp(
    q_in: Any, gq: Any, gh: Any, dt: Any, max_rad: float, hold_s: float, xp: Any = np
) -> tuple[Any, Any]:
    """Rotation gate step: a quaternion that jumps more than ``max_rad`` from the held one is
    replaced by it for up to ``hold_s``; returns ``(quaternions, held seconds)``."""
    held = gh + dt
    rej = (2.0 * xp.arccos(xp.clip(xp.abs(xp.sum(q_in * gq, axis=-1)), 0.0, 1.0)) > max_rad) & (held <= hold_s)
    return xp.where(rej[..., None], gq, q_in), xp.where(rej, held, 0.0)


def pos_gate_step_xp(
    x: Any,
    gx: Any,
    gx_raw: Any,
    gv: Any,
    gheld: Any,
    dt: Any,
    max_inn: float,
    hold_s: float,
    speed_gain: float,
    xp: Any = np,
) -> tuple[Any, Any, Any, Any, Any]:
    """Position gate step (constant-velocity prediction): an innovation beyond ``max_inn``
    (widened by ``speed_gain`` times the speed) holds the prediction for up to ``hold_s``; returns the
    output, raw input, velocity, held seconds and the held (rejected) mask."""
    pred = gx + gv * dt
    held = gheld + dt
    outlier = xp.minimum(
        xp.linalg.norm(x - pred, axis=-1), xp.linalg.norm(x - gx, axis=-1)
    ) > max_inn + speed_gain * dt * xp.linalg.norm(gv, axis=-1)
    rej = outlier & (held <= hold_s)
    out = xp.where(rej[..., None], pred, x)
    return (
        out,
        x,
        xp.where(rej[..., None], gv, xp.where(outlier[..., None], (x - gx_raw) / dt, (out - gx) / dt)),
        xp.where(rej, held, 0.0),
        rej,
    )


def _euro_step_xp(
    x: Any,
    xf: Any,
    xraw: Any,
    dxf: Any,
    y: Any,
    dt: Any,
    min_fc: float,
    beta: float,
    d_fc: float,
    isotropic: bool,
    dz: tuple[float, float] | None,
    xp: Any,
) -> tuple[Any, Any, Any, Any]:
    ad = _alpha_xp(d_fc, dt)
    dxf_n = ad * ((x - xraw) / dt) + (1.0 - ad) * dxf
    a = _alpha_xp(min_fc + beta * (xp.linalg.norm(dxf_n, axis=-1, keepdims=True) if isotropic else xp.abs(dxf_n)), dt)
    xf_n = a * x + (1.0 - a) * xf
    dev = xf_n - y
    return (
        xf_n,
        x,
        dxf_n,
        (
            xf_n
            if dz is None
            else y
            + soft_deadzone_gain(xp.linalg.norm(dev, axis=-1, keepdims=True) if isotropic else xp.abs(dev), *dz, xp)
            * dev
        ),
    )


def _so3_euro_step_xp(
    qn: Any,
    qf: Any,
    qraw: Any,
    omf: Any,
    qout: Any,
    dt: Any,
    min_fc: float,
    beta: float,
    d_fc: float,
    dz_rad: tuple[float, float] | None,
    xp: Any,
) -> tuple[Any, Any, Any, Any]:
    qn_al = xp.where(xp.sum(qraw * qn, axis=-1, keepdims=True) < 0.0, -qn, qn)
    ad = _alpha_xp(d_fc, dt)
    om_n = ad * (quat_log_xp(quat_mul_xp(quat_conj_xp(qraw, xp), qn_al, xp), xp) / dt) + (1.0 - ad) * omf
    qf_n = quat_slerp_xp(qf, qn, _alpha_xp(min_fc + beta * xp.linalg.norm(om_n, axis=-1), dt), xp)
    return qf_n, qn_al, om_n, (qf_n if dz_rad is None else _so3_dz_xp(qout, qf_n, dz_rad, xp))


class _EuroBase:
    def __init__(self, min_cutoff_hz: float, beta: float, d_cutoff_hz: float) -> None:
        _check_pos("min_cutoff_hz", min_cutoff_hz)
        _check_pos("d_cutoff_hz", d_cutoff_hz)
        if not (0.0 <= beta < math.inf):
            raise ValueError("beta must be finite and >= 0")
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self._s: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None


class OneEuroFilter(_EuroBase):
    """Causal adaptive low-pass filter (Casiez et al., CHI 2012) for Euclidean vectors or joint arrays.

    ``isotropic`` drives the cutoff of each row (last axis, e.g. one 3-D point) by the norm of its filtered
    velocity instead of each coordinate's own speed, so all coordinates of a point share one smoothing factor:
    a diagonal or curved path is smoothed like an axis-aligned one, and the output does not depend on the
    frame the points are expressed in. ``deadzone`` ``(inner, outer)`` (input units; per row when isotropic,
    per element otherwise) holds the output while the low-passed signal stays within ``inner`` of it and
    follows it fully beyond ``outer`` (:func:`soft_deadzone_gain`), removing residual stationary jitter."""

    def __init__(
        self,
        min_cutoff_hz: float = 1.5,
        beta: float = 0.05,
        d_cutoff_hz: float = 1.0,
        *,
        isotropic: bool = False,
        deadzone: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(min_cutoff_hz, beta, d_cutoff_hz)
        self.isotropic = bool(isotropic)
        self.deadzone = _check_deadzone(deadzone, "deadzone")

    def reset(self, x0: np.ndarray | None = None) -> None:
        arr = None if x0 is None else _check_arr(x0, min_ndim=1 if self.isotropic else 0).copy()
        self._s = None if arr is None else (arr, arr.copy(), np.zeros_like(arr), arr.copy())

    def step(self, x: np.ndarray, dt: float) -> np.ndarray:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        _check_pos("dt", dt)
        arr = _check_arr(x, None if self._s is None else self._s[0], min_ndim=1 if self.isotropic else 0)
        if self._s is None:
            self.reset(arr)
            return arr.copy()
        xf, rx, dxf, y = _euro_step_xp(
            arr, *self._s, dt, self.min_cutoff_hz, self.beta, self.d_cutoff_hz, self.isotropic, self.deadzone, np
        )
        self._s = (xf, rx.copy(), dxf, y)
        return y.copy()


class CausalSO3Filter(_EuroBase):
    """Causal geodesic exponential / One-Euro smoothing on SO(3) over wxyz quaternions of shape (..., 4).

    ``deadzone_rad`` ``(inner, outer)`` holds each output orientation while the smoothed one stays within
    ``inner`` radians of it and follows it fully beyond ``outer`` (:func:`soft_deadzone_gain`)."""

    def __init__(
        self,
        min_cutoff_hz: float = 2.0,
        beta: float = 0.0,
        d_cutoff_hz: float = 1.0,
        *,
        deadzone_rad: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(min_cutoff_hz, beta, d_cutoff_hz)
        self.deadzone_rad = _check_deadzone(deadzone_rad, "deadzone_rad")

    def reset(self, q0: np.ndarray | None = None) -> None:
        qn = None if q0 is None else normalize_quat_wxyz(q0)
        self._s = None if qn is None else (qn, qn.copy(), np.zeros(qn.shape[:-1] + (3,)), qn.copy())

    def step(self, q: np.ndarray, dt: float) -> np.ndarray:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        _check_pos("dt", dt)
        qn = normalize_quat_wxyz(q)
        if self._s is None:
            self.reset(qn)
            return qn.copy()
        _check_arr(qn, self._s[0])
        self._s = _so3_euro_step_xp(
            qn, *self._s, dt, self.min_cutoff_hz, self.beta, self.d_cutoff_hz, self.deadzone_rad, np
        )
        return self._s[3].copy()


class CausalPoseFilter:
    """Paired causal One-Euro position filter and SO(3) geodesic orientation filter."""

    def __init__(
        self,
        pos_min_cutoff_hz: float = 2.0,
        pos_beta: float = 0.1,
        rot_min_cutoff_hz: float = 2.0,
        rot_beta: float = 0.1,
        d_cutoff_hz: float = 1.0,
        *,
        pos_isotropic: bool = False,
        pos_deadzone: tuple[float, float] | None = None,
        rot_deadzone_rad: tuple[float, float] | None = None,
    ) -> None:
        self.pos_filter = OneEuroFilter(
            pos_min_cutoff_hz, pos_beta, d_cutoff_hz, isotropic=pos_isotropic, deadzone=pos_deadzone
        )
        self.rot_filter = CausalSO3Filter(rot_min_cutoff_hz, rot_beta, d_cutoff_hz, deadzone_rad=rot_deadzone_rad)

    def reset(self, pose0: Pose | np.ndarray | None = None) -> None:
        if pose0 is None or isinstance(pose0, Pose):
            self.pos_filter.reset(None if pose0 is None else pose0.pos)
            self.rot_filter.reset(None if pose0 is None else pose0.quat_wxyz)
            return
        arr = np.asarray(pose0, dtype=np.float64)
        if arr.shape[-1] != 7:
            raise ValueError(f"pose array must have last dim 7, got {arr.shape}")
        self.pos_filter.reset(arr[..., :3])
        self.rot_filter.reset(arr[..., 3:7])

    def step(self, pose: Pose, dt: float) -> Pose:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        return Pose(self.pos_filter.step(pose.pos, dt), self.rot_filter.step(pose.quat_wxyz, dt))

    def step_array(self, poses_vec7: np.ndarray, dt: float) -> np.ndarray:
        arr = np.asarray(poses_vec7, dtype=np.float64)
        if arr.shape[-1] != 7:
            raise ValueError(f"poses_vec7 must have last dim 7, got {arr.shape}")
        return np.concatenate(
            [self.pos_filter.step(arr[..., :3], dt), self.rot_filter.step(arr[..., 3:7], dt)], axis=-1
        )


class CausalPositionGate:
    """Causal innovation gate for point tracks of shape (..., 3) against impulsive tracker glitches.

    A sample further than ``max_innovation`` from both the point's last output (it stopped) and that output
    moved on at the point's velocity (it kept going) is replaced by the latter, leaving the velocity unchanged,
    for at most ``hold_s`` seconds; after that the sample is accepted as the new truth, moving at the velocity of
    the last two raw samples (true for a fast move and for a held offset alike). ``speed_gain`` widens the gate
    by that fraction of the point's last step, since a fast point can turn further in one sample. Run it before
    any filter that differentiates its input, so a spike never opens the filter's bandwidth."""

    def __init__(self, max_innovation: float, hold_s: float, speed_gain: float = 0.0) -> None:
        _check_pos("max_innovation", max_innovation)
        if not (0.0 <= hold_s < math.inf) or not (0.0 <= speed_gain < math.inf):
            raise ValueError("hold_s and speed_gain must be finite and >= 0")
        self.max_innovation = float(max_innovation)
        self.hold_s = float(hold_s)
        self.speed_gain = float(speed_gain)
        self.reset()

    def reset(self) -> None:
        self._s: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.rejected: np.ndarray | None = None

    def step(self, x: np.ndarray, dt: float) -> np.ndarray:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        _check_pos("dt", dt)
        arr = _check_arr(x, min_ndim=1)
        if self._s is None or arr.shape != self._s[0].shape:
            self._s = (arr.copy(), arr.copy(), np.zeros_like(arr), np.zeros(arr.shape[:-1]))
            self.rejected = np.zeros(arr.shape[:-1], dtype=bool)
            return arr.copy()
        out, rx, v, held, self.rejected = pos_gate_step_xp(
            arr, *self._s, dt, self.max_innovation, self.hold_s, self.speed_gain
        )
        self._s = (out, rx.copy(), v, held)
        return out.copy()


@dataclass(frozen=True)
class SE3KalmanParams:
    """Tuning of the adaptive constant-velocity Kalman input filter (positions in m, rotations in rad).

    ``*_meas_std`` is the per-axis sensor noise the filter assumes and ``*_accel_std`` the white-noise acceleration
    of quiet motion. A running mean of the innovation (time constant ``adapt_tau_s``) beyond ``adapt_bias_sigma`` of
    its white-noise spread, or a single innovation beyond ``adapt_jump_sigma``, is read as unmodelled acceleration
    (times ``adapt_gain``) and raises the process noise, at most to ``*_accel_std_max``. An innovation beyond
    ``huber_k`` Mahalanobis sigmas is down-weighted; one beyond ``*_gate_sigma``, or an orientation innovation beyond
    ``rot_gate_rad`` (a tracker flip: no limb turns that much more than predicted within a frame), is rejected and the
    filter coasts; with ``joint_gate`` a pose filter rejects position and orientation together (for at most
    ``resync_s`` of the other channel's rejection). A position rejection lasting longer than ``resync_s`` re-syncs to
    the measurement (a real jump that persists), an orientation rejection after ``rot_resync_s`` (as long as the
    One-Euro path holds a flip). ``None`` turns the Huber weight or a gate off."""

    pos_meas_std: float = 0.004
    pos_accel_std: float = 1.0
    pos_accel_std_max: float = 100.0
    rot_meas_std: float = math.radians(1.5)
    rot_accel_std: float = 30.0
    rot_accel_std_max: float = 1000.0
    adapt_tau_s: float = 0.05
    adapt_bias_sigma: float = 2.0
    adapt_jump_sigma: float = 3.0
    adapt_gain: float = 1.0
    huber_k: float | None = None
    pos_gate_sigma: float | None = 40.0
    rot_gate_sigma: float | None = 25.0
    rot_gate_rad: float | None = 2.1
    joint_gate: bool = True
    resync_s: float = 0.08
    rot_resync_s: float = 0.5

    def __post_init__(self) -> None:
        for nm in (
            "pos_meas_std",
            "pos_accel_std",
            "rot_meas_std",
            "rot_accel_std",
            "adapt_tau_s",
            "resync_s",
            "rot_resync_s",
        ):
            _check_pos(nm, getattr(self, nm))
        if (
            self.pos_accel_std_max < self.pos_accel_std
            or self.rot_accel_std_max < self.rot_accel_std
            or min(self.adapt_bias_sigma, self.adapt_jump_sigma, self.adapt_gain) < 0.0
        ):
            raise ValueError("invalid SE3KalmanParams bounds")
        for nm in ("huber_k", "pos_gate_sigma", "rot_gate_sigma", "rot_gate_rad"):
            if getattr(self, nm) is not None:
                _check_pos(nm, getattr(self, nm))

    def pos_scaled(self, scale: float) -> SE3KalmanParams:
        """The same filter for positions given in units ``scale`` times smaller than metres (e.g. 100 for cm)."""
        _check_pos("scale", scale)
        return replace(
            self,
            pos_meas_std=self.pos_meas_std * scale,
            pos_accel_std=self.pos_accel_std * scale,
            pos_accel_std_max=self.pos_accel_std_max * scale,
        )


HAND_KEYPOINT_KALMAN = SE3KalmanParams(pos_gate_sigma=7.0)
_CV_KF_KEYS = ("x", "v", "lr", "y", "cov", "bias", "sa2", "rej")
_SO3_KF_KEYS = ("q", "om", "lr", "qo", "cov", "bias", "sa2", "rej")


def _kf_begin_xp(
    v_in: Any,
    dt: Any,
    s0: Any,
    rate: Any,
    cov: Any,
    sa2: Any,
    rej: Any,
    prm: SE3KalmanParams,
    is_so3: bool,
    xp: Any = np,
) -> tuple[Any, Any, Any, Any, Any]:
    if is_so3:
        pred = quat_norm_xp(quat_mul_xp(s0, quat_exp_xp(rate * dt, xp), xp), xp)
        meas = xp.where(xp.sum(pred * v_in, axis=-1, keepdims=True) < 0.0, -v_in, v_in)
        inn = quat_log_xp(quat_mul_xp(quat_conj_xp(pred, xp), meas, xp), xp)
        m_var = prm.rot_meas_std**2
        g_sig = prm.rot_gate_sigma
        g_abs = prm.rot_gate_rad
    else:
        meas = v_in
        pred = s0 + rate * dt
        inn = meas - pred
        m_var = prm.pos_meas_std**2
        g_sig = prm.pos_gate_sigma
        g_abs = None
    sp = dt + rej
    sp2 = sp * sp
    dist = xp.sqrt(
        xp.sum(inn * inn, axis=-1)
        / (cov[..., 0] + 2.0 * sp * cov[..., 1] + sp2 * cov[..., 2] + sa2 * (0.25 * sp2 * sp2) + m_var)
    )
    gated = xp.zeros(dist.shape, dtype=bool) if g_sig is None else (dist > g_sig)
    return meas, pred, inn, dist, (gated if g_abs is None else (gated | (xp.sum(inn * inn, axis=-1) > g_abs * g_abs)))


def _kf_finish_xp(
    ctx: tuple[Any, ...],
    dt: Any,
    gated: Any,
    rate: Any,
    klr: Any,
    kout: Any,
    cov: Any,
    bias: Any,
    sa2: Any,
    rej: Any,
    prm: SE3KalmanParams,
    dz: tuple[float, float] | None,
    is_so3: bool,
    xp: Any = np,
) -> tuple[Any, ...]:
    meas, pred, inn, dist = ctx[:4]
    m_std, a_std, a_max, res_s = (
        (prm.rot_meas_std, prm.rot_accel_std, prm.rot_accel_std_max, prm.rot_resync_s)
        if is_so3
        else (prm.pos_meas_std, prm.pos_accel_std, prm.pos_accel_std_max, prm.resync_s)
    )
    m_var = m_std**2
    a_var = a_std**2
    a_var_max = a_max**2
    iv_var = (0.03 * a_max) ** 2
    dim = inn.shape[-1]
    span = dt + rej
    span2 = span * span
    span4 = span2 * span2
    pp = cov[..., 0] + 2.0 * span * cov[..., 1] + span2 * cov[..., 2]
    pv = cov[..., 1] + span * cov[..., 2]
    vv = cov[..., 2]
    s_prior = pp + sa2 * (0.25 * span4) + m_var
    w = xp.ones_like(dist) if prm.huber_k is None else xp.minimum(1.0, prm.huber_k / xp.maximum(dist, 1e-300))
    beta = 1.0 - xp.exp(-dt / prm.adapt_tau_s)
    bias_n = xp.where(gated[..., None], bias, (1.0 - beta) * bias + beta * w[..., None] * inn)
    ex = xp.maximum(
        xp.sum(bias_n * bias_n, axis=-1) / dim - prm.adapt_bias_sigma**2 * s_prior * beta / (2.0 - beta),
        w * xp.sum(inn * inn, axis=-1) / dim - prm.adapt_jump_sigma**2 * s_prior,
    )
    sa2_c = xp.minimum(a_var + prm.adapt_gain * 4.0 * xp.maximum(ex, 0.0) / span4, a_var_max)
    extra = sa2_c - a_var
    pp, pv, vv = (
        pp + sa2_c * (0.25 * span4),
        pv + (a_var * 0.5 + extra * 0.375) * span2 * span,
        vv + (a_var + extra * 0.75) * span2,
    )
    s = pp + m_var / w
    k_p = xp.where(gated, 0.0, pp / s)
    k_v = xp.where(gated, 0.0, pv / s)
    cov_n = xp.where(gated[..., None], cov, xp.stack([(1.0 - k_p) * pp, (1.0 - k_p) * pv, vv - k_v * pv], axis=-1))
    sa2_n = xp.where(gated, sa2, sa2_c)
    rej_n = xp.where(gated, rej + dt, 0.0)
    res = rej_n > res_s
    ic = xp.broadcast_to(xp.array([m_var, 0.0, iv_var], dtype=cov.dtype), cov.shape)
    if is_so3:
        s0_n = xp.where(
            res[..., None], meas, quat_norm_xp(quat_mul_xp(pred, quat_exp_xp(k_p[..., None] * inn, xp), xp), xp)
        )
        rt_n = xp.where(
            res[..., None],
            quat_log_xp(quat_mul_xp(quat_conj_xp(klr, xp), meas, xp), xp) / dt,
            rate + k_v[..., None] * inn,
        )
        out_n = s0_n if dz is None else xp.where(res[..., None], s0_n, _so3_dz_xp(kout, s0_n, dz, xp))
    else:
        s0_n = xp.where(res[..., None], meas, pred + k_p[..., None] * inn)
        rt_n = xp.where(res[..., None], (meas - klr) / dt, rate + k_v[..., None] * inn)
        out_n = (
            s0_n
            if dz is None
            else xp.where(
                res[..., None],
                s0_n,
                kout + soft_deadzone_gain(xp.linalg.norm(s0_n - kout, axis=-1, keepdims=True), *dz, xp) * (s0_n - kout),
            )
        )
    return (
        s0_n,
        rt_n,
        xp.where(gated[..., None], meas, klr),
        out_n,
        xp.where(res[..., None], ic, cov_n),
        xp.where(res[..., None], 0.0, bias_n),
        xp.where(res, a_var, sa2_n),
        xp.where(res, 0.0, rej_n),
        res,
    )


def _kf_init_xp(
    v_in: Any, st: tuple[Any, ...], mask: Any, prm: SE3KalmanParams, is_so3: bool, xp: Any
) -> tuple[Any, ...]:
    m_std, a_std, a_max = (
        (prm.rot_meas_std, prm.rot_accel_std, prm.rot_accel_std_max)
        if is_so3
        else (prm.pos_meas_std, prm.pos_accel_std, prm.pos_accel_std_max)
    )
    ic = xp.broadcast_to(xp.array([m_std**2, 0.0, (0.03 * a_max) ** 2], dtype=st[4].dtype), st[4].shape)
    ma = xp.asarray(mask, dtype=bool)
    m1 = xp.reshape(ma, ma.shape + (1,) * (st[0].ndim - ma.ndim)) if ma.ndim < st[0].ndim else ma
    ms = (
        ma[..., 0]
        if ma.ndim > st[6].ndim
        else (xp.reshape(ma, ma.shape + (1,) * (st[6].ndim - ma.ndim)) if ma.ndim < st[6].ndim else ma)
    )
    return (
        xp.where(m1, st[0], v_in),
        xp.where(m1, st[1], 0.0),
        xp.where(m1, st[2], v_in),
        xp.where(m1, st[3], v_in),
        xp.where(m1, st[4], ic),
        xp.where(m1, st[5], 0.0),
        xp.where(ms, st[6], a_std**2),
        xp.where(ms, st[7], 0.0),
    )


class _KalmanBase:
    _is_so3 = False

    def __init__(self, params: SE3KalmanParams | None, dz: tuple[float, float] | None, dz_name: str) -> None:
        self.params = p = SE3KalmanParams() if params is None else params
        self._dz = _check_deadzone(dz, dz_name)
        m, a, am = (
            (p.rot_meas_std, p.rot_accel_std, p.rot_accel_std_max)
            if self._is_so3
            else (p.pos_meas_std, p.pos_accel_std, p.pos_accel_std_max)
        )
        self._mv = m**2
        self._av = a**2
        self._iv = (0.03 * am) ** 2
        self._st = None
        self._resynced = np.zeros(0, dtype=bool)

    def reset(self, v0: np.ndarray | None = None) -> None:
        if v0 is None:
            self._st = None
            self._resynced = np.zeros(0, dtype=bool)
            return
        v = normalize_quat_wxyz(v0) if self._is_so3 else _check_arr(v0, min_ndim=1).copy()
        lead = v.shape[:-1]
        dim = 3 if self._is_so3 else v.shape[-1]
        self._st = (
            v,
            np.zeros(lead + (dim,)),
            v.copy(),
            v.copy(),
            np.broadcast_to([self._mv, 0.0, self._iv], lead + (3,)).copy(),
            np.zeros(lead + (dim,)),
            np.full(lead, self._av),
            np.zeros(lead),
        )
        self._resynced = np.zeros(lead, dtype=bool)

    @property
    def rejected(self) -> np.ndarray:
        """Per point: the last measurement was rejected by the gate."""
        return np.zeros(0, dtype=bool) if self._st is None else (self._st[7] > 0.0)

    @property
    def resynced(self) -> np.ndarray:
        """Per point: the last step re-synced after a persistent rejection."""
        return self._resynced.copy()

    def _begin(self, val: np.ndarray, dt: float) -> tuple[np.ndarray, ...] | None:
        _check_pos("dt", dt)
        v = (
            normalize_quat_wxyz(val)
            if self._is_so3
            else _check_arr(val, None if self._st is None else self._st[0], min_ndim=1)
        )
        if self._st is None:
            self.reset(v)
            return None
        if self._is_so3:
            _check_arr(v, self._st[0])
        return _kf_begin_xp(
            v, dt, self._st[0], self._st[1], self._st[4], self._st[6], self._st[7], self.params, self._is_so3
        )

    def _finish(self, ctx: tuple[np.ndarray, ...], dt: float, gated: np.ndarray) -> np.ndarray:
        assert self._st is not None
        fin = _kf_finish_xp(
            ctx,
            dt,
            gated,
            self._st[1],
            self._st[2],
            self._st[3],
            self._st[4],
            self._st[5],
            self._st[6],
            self._st[7],
            self.params,
            self._dz,
            self._is_so3,
        )
        self._st = fin[:8]
        self._resynced = fin[8]
        return self._st[3].copy()

    def step(self, val: np.ndarray, dt: float) -> np.ndarray:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        ctx = self._begin(val, dt)
        if ctx is None:
            assert self._st is not None
            return self._st[0].copy()
        return self._finish(ctx, dt, ctx[4])


class CausalCVKalmanFilter(_KalmanBase):
    """Causal adaptive constant-velocity Kalman filter on R^D for arrays of shape (..., D).

    State per point is ``[value, velocity]`` with transition ``x += v * dt``, so a constant-velocity ramp is tracked
    without steady-state lag; process noise grows with the innovation (see ``SE3KalmanParams``), and a gated outlier
    leaves the state on its prediction. An optional output ``deadzone`` ``(inner, outer)`` removes residual
    stationary micro-tremor without biasing the internal Kalman state."""

    def __init__(self, params: SE3KalmanParams | None = None, *, deadzone: tuple[float, float] | None = None) -> None:
        super().__init__(params, deadzone, "deadzone")
        self.deadzone = self._dz

    @property
    def velocity(self) -> np.ndarray | None:
        return None if self._st is None else self._st[1].copy()


class CausalSO3ESKF(_KalmanBase):
    """Causal adaptive error-state Kalman filter on SO(3) for wxyz quaternions of shape (..., 4).

    State per rotation is ``(q, omega)`` with body-frame angular velocity; the prediction is the geodesic
    ``q * exp(omega * dt)`` and the update is made in the tangent space at the prediction, so the antipodal
    quaternion ``-q`` is the same measurement and a constant-rate spin is tracked without steady-state lag.
    An optional output ``deadzone_rad`` ``(inner, outer)`` holds stationary micro-jitter without biasing state."""

    _is_so3 = True

    def __init__(
        self, params: SE3KalmanParams | None = None, *, deadzone_rad: tuple[float, float] | None = None
    ) -> None:
        super().__init__(params, deadzone_rad, "deadzone_rad")
        self.deadzone_rad = self._dz

    @property
    def angular_velocity(self) -> np.ndarray | None:
        return None if self._st is None else self._st[1].copy()


class CausalSE3KalmanFilter(CausalPoseFilter):
    """Paired adaptive constant-velocity Kalman position filter and SO(3) error-state Kalman orientation filter.

    With ``params.joint_gate`` a sample whose position or orientation fails its gate is rejected whole: a tracker
    glitch corrupts the pose, and the orientation flip that usually comes with it is far easier to detect than the
    jump, which at 30 Hz can be as large as a real punch or kick."""

    def __init__(
        self,
        params: SE3KalmanParams | None = None,
        *,
        pos_deadzone: tuple[float, float] | None = None,
        rot_deadzone_rad: tuple[float, float] | None = None,
    ) -> None:
        self.params = SE3KalmanParams() if params is None else params
        self.pos_filter, self.rot_filter = (
            CausalCVKalmanFilter(self.params, deadzone=pos_deadzone),
            CausalSO3ESKF(self.params, deadzone_rad=rot_deadzone_rad),
        )

    def _step_pq(self, pos: np.ndarray, quat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        pf = self.pos_filter
        rf = self.rot_filter
        assert isinstance(pf, CausalCVKalmanFilter) and isinstance(rf, CausalSO3ESKF)
        if not self.params.joint_gate:
            return pf.step(pos, dt), rf.step(quat, dt)
        cp = pf._begin(pos, dt)
        cq = rf._begin(quat, dt)
        if cp is None or cq is None:
            pf.reset(pos)
            rf.reset(quat)
            assert pf._st is not None and rf._st is not None
            return pf._st[0].copy(), rf._st[0].copy()
        assert pf._st is not None and rf._st is not None
        p_rej = pf._st[7]
        r_rej = rf._st[7]
        w = self.params.resync_s
        return pf._finish(cp, dt, cp[4] | (cq[4] & (r_rej <= w))), rf._finish(cq, dt, cq[4] | (cp[4] & (p_rej <= w)))

    def step(self, pose: Pose, dt: float) -> Pose:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        return Pose(*self._step_pq(pose.pos, pose.quat_wxyz, dt))

    def step_array(self, poses_vec7: np.ndarray, dt: float) -> np.ndarray:
        arr = np.asarray(poses_vec7, dtype=np.float64)
        if arr.shape[-1] != 7:
            raise ValueError(f"poses_vec7 must have last dim 7, got {arr.shape}")
        return np.concatenate(self._step_pq(arr[..., :3], arr[..., 3:7], dt), axis=-1)


def _clamp_xp(q: Any, q_min: Any | None, q_max: Any | None, xp: Any = np) -> Any:
    out = q if q_min is None else xp.maximum(q, q_min)
    return out if q_max is None else xp.minimum(out, q_max)


def joint_limiter_step_xp(
    target: Any,
    q_prev: Any,
    v_prev: Any,
    dt: Any,
    vel_max: Any,
    acc_max: Any | None = None,
    q_min: Any | None = None,
    q_max: Any | None = None,
    *,
    isotropic: bool = False,
    xp: Any = np,
) -> tuple[Any, Any]:
    """Joint limiter step: clamp the target to the limits, then its velocity to ``vel_max``
    and the change of velocity to ``acc_max * dt`` (per joint, or by one common factor with
    ``isotropic``); returns ``(q, v)``."""
    v = (_clamp_xp(target, q_min, q_max, xp) - q_prev) / dt
    if isotropic:
        if acc_max is not None:
            dv_max = acc_max * dt
            dv = v - v_prev
            dvn = xp.linalg.norm(dv, axis=-1, keepdims=True)
            v = xp.where(
                dvn > dv_max,
                v_prev + dv * (dv_max / xp.maximum(dvn, 1e-300)),
                v,
            )
        vn = xp.linalg.norm(v, axis=-1, keepdims=True)
        v = xp.where(vn > vel_max, v * (vel_max / xp.maximum(vn, 1e-300)), v)
    else:
        v = xp.clip(
            v if acc_max is None else xp.clip(v, v_prev - acc_max * dt, v_prev + acc_max * dt), -vel_max, vel_max
        )
    qn = _clamp_xp(q_prev + v * dt, q_min, q_max, xp)
    return qn, (qn - q_prev) / dt


class CausalJointLimiter:
    """Strictly causal joint position, velocity, and acceleration rate limiter.

    With ``isotropic=True``, velocity (and acceleration, if set) are bounded by the Euclidean norm along the last
    axis rather than independently per coordinate, so diagonal 3-D motions obey the same speed cap as axis-aligned
    ones."""

    def __init__(
        self,
        vel_max: np.ndarray | float,
        acc_max: np.ndarray | float | None = None,
        *,
        q_min: np.ndarray | None = None,
        q_max: np.ndarray | None = None,
        isotropic: bool = False,
    ) -> None:
        self.vel_max = _check_arr(vel_max).copy()
        self.acc_max = None if acc_max is None else _check_arr(acc_max).copy()
        if np.any(self.vel_max <= 0.0) or (self.acc_max is not None and np.any(self.acc_max <= 0.0)):
            raise ValueError("vel_max and acc_max must be finite and > 0")
        self.q_min = None if q_min is None else np.asarray(q_min, dtype=np.float64).copy()
        self.q_max = None if q_max is None else np.asarray(q_max, dtype=np.float64).copy()
        self.isotropic = bool(isotropic)
        if self.q_min is not None and self.q_max is not None and np.any(self.q_min > self.q_max):
            raise ValueError("q_min must be <= q_max")
        if self.isotropic and (self.vel_max.ndim > 0 or (self.acc_max is not None and self.acc_max.ndim > 0)):
            raise ValueError("isotropic CausalJointLimiter requires scalar vel_max and acc_max")
        self._q = self._v = None

    def reset(self, q0: np.ndarray | None = None) -> None:
        self._q, self._v = (
            (None, None)
            if q0 is None
            else (_clamp_xp(_check_arr(q0).copy(), self.q_min, self.q_max), np.zeros_like(_check_arr(q0)))
        )

    @property
    def velocity(self) -> np.ndarray | None:
        return None if self._v is None else self._v.copy()

    def step(self, q_target: np.ndarray, dt: float) -> np.ndarray:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        _check_pos("dt", dt)
        tgt = _clamp_xp(_check_arr(q_target, self._q), self.q_min, self.q_max)
        if self._q is None:
            self.reset(tgt)
            return self._q.copy()
        self._q, self._v = joint_limiter_step_xp(
            tgt, self._q, self._v, dt, self.vel_max, self.acc_max, self.q_min, self.q_max, isotropic=self.isotropic
        )
        return self._q.copy()


class FlatLayout:
    """Named slices of one flat float state vector (the causal filters' state inside a jitted scan)."""

    def __init__(self, *groups: Mapping[str, int]) -> None:
        self.idx = {}
        self.dim = 0
        for g in groups:
            for k, sz in g.items():
                self.idx[k], self.dim = (self.dim, self.dim + sz), self.dim + sz

    def sl(self, sv: Any, key: str, shape: tuple[int, ...] | None = None) -> Any:
        a, b = self.idx[key]
        return sv[a:b].reshape(shape) if shape is not None else sv[a:b]

    def put(self, sv: Any, **updates: Any) -> Any:
        for key, val in updates.items():
            a, b = self.idx[key]
            sv = sv.at[a:b].set(val.reshape(b - a))
        return sv

    def sl_kf(self, sv: Any, pfx: str, n: int, is_so3: bool) -> tuple[Any, ...]:
        """The eight state arrays of the Kalman slots ``pfx`` (``n`` channels)."""
        keys, d0 = (_SO3_KF_KEYS, 4) if is_so3 else (_CV_KF_KEYS, 3)
        return (
            *(self.sl(sv, f"{pfx}_{k}", (n, d)) for k, d in zip(keys[:6], (d0, 3, d0, d0, 3, 3), strict=True)),
            self.sl(sv, f"{pfx}_sa2"),
            self.sl(sv, f"{pfx}_rej"),
        )

    @staticmethod
    def euro_slots(pfx: str, n: int) -> dict[str, int]:
        return {f"{pfx}_{s}": 3 * n for s in ("xf", "xr", "dx", "y")}

    @staticmethod
    def so3_euro_slots(pfx: str, n: int) -> dict[str, int]:
        return {f"{pfx}_{s}": d * n for s, d in (("qf", 4), ("qr", 4), ("om", 3), ("qo", 4))}

    @staticmethod
    def cv_kf_slots(pfx: str, n: int) -> dict[str, int]:
        return {f"{pfx}_{s}": d * n for s, d in zip(_CV_KF_KEYS, (3, 3, 3, 3, 3, 3, 1, 1), strict=True)}

    @staticmethod
    def so3_kf_slots(pfx: str, n: int) -> dict[str, int]:
        return {f"{pfx}_{s}": d * n for s, d in zip(_SO3_KF_KEYS, (4, 3, 4, 4, 3, 3, 1, 1), strict=True)}


def _bcast_mask(mask: Any, target: Any, xp: Any) -> Any:
    ma = xp.asarray(mask, dtype=bool)
    return xp.reshape(ma, ma.shape + (1,) * (target.ndim - ma.ndim)) if ma.ndim < target.ndim else ma


def flat_euro_step_xp(
    sv: Any,
    lay: FlatLayout,
    pfx: str,
    n_ch: int,
    x_in: Any,
    dt: Any,
    min_fc: float,
    beta: float,
    d_fc: float,
    isotropic: bool,
    dz: Any,
    mask: Any,
    xp: Any,
) -> tuple[Any, Any]:
    """One-Euro step of the slots ``pfx`` of a flat state; channels where ``mask`` is False
    start from the input. Returns ``(state, filtered)``."""
    m = _bcast_mask(mask, x_in, xp)
    xf, xr, dx, yo = _euro_step_xp(
        x_in,
        *(lay.sl(sv, f"{pfx}_{s}", (n_ch, 3)) for s in ("xf", "xr", "dx", "y")),
        dt,
        min_fc,
        beta,
        d_fc,
        isotropic,
        dz,
        xp,
    )
    yo = xp.where(m, yo, x_in)
    return lay.put(
        sv,
        **{
            f"{pfx}_xf": xp.where(m, xf, x_in),
            f"{pfx}_xr": xp.where(m, xr, x_in),
            f"{pfx}_dx": xp.where(m, dx, 0.0),
            f"{pfx}_y": yo,
        },
    ), yo


def flat_so3_euro_step_xp(
    sv: Any,
    lay: FlatLayout,
    pfx: str,
    n_ch: int,
    q_in: Any,
    dt: Any,
    min_fc: float,
    beta: float,
    d_fc: float,
    dz_rad: Any,
    mask: Any,
    xp: Any,
) -> tuple[Any, Any]:
    m = _bcast_mask(mask, q_in, xp)
    qf, qr, om, qo = _so3_euro_step_xp(
        q_in,
        lay.sl(sv, f"{pfx}_qf", (n_ch, 4)),
        lay.sl(sv, f"{pfx}_qr", (n_ch, 4)),
        lay.sl(sv, f"{pfx}_om", (n_ch, 3)),
        lay.sl(sv, f"{pfx}_qo", (n_ch, 4)),
        dt,
        min_fc,
        beta,
        d_fc,
        dz_rad,
        xp,
    )
    qo = xp.where(m, qo, q_in)
    return lay.put(
        sv,
        **{
            f"{pfx}_qf": xp.where(m, qf, q_in),
            f"{pfx}_qr": xp.where(m, qr, q_in),
            f"{pfx}_om": xp.where(m, om, 0.0),
            f"{pfx}_qo": qo,
        },
    ), qo


def flat_kf_step_xp(
    sv: Any,
    lay: FlatLayout,
    pfx: str,
    n_ch: int,
    v_in: Any,
    dt: Any,
    prm: SE3KalmanParams,
    dz: Any,
    mask: Any,
    is_so3: bool,
    xp: Any,
) -> tuple[Any, Any, Any]:
    """Kalman step (constant velocity, or SO(3) error state with ``is_so3``) of the slots ``pfx``
    of a flat state; returns ``(state, filtered, rejected)``."""
    s0, rt, lr, out, cov, bias, sa2, rej = lay.sl_kf(sv, pfx, n_ch, is_so3)
    ctx = _kf_begin_xp(v_in, dt, s0, rt, cov, sa2, rej, prm, is_so3, xp)
    fin = _kf_finish_xp(ctx, dt, ctx[4], rt, lr, out, cov, bias, sa2, rej, prm, dz, is_so3, xp)
    st = _kf_init_xp(v_in, fin[:8], mask, prm, is_so3, xp)
    return (
        lay.put(sv, **{f"{pfx}_{k}": v for k, v in zip(_SO3_KF_KEYS if is_so3 else _CV_KF_KEYS, st, strict=True)}),
        st[3],
        xp.where(mask, xp.any(fin[8]), False),
    )


def flat_se3_kf_step_xp(
    sv: Any,
    lay: FlatLayout,
    ppfx: str,
    qpfx: str,
    n_ch: int,
    p_in: Any,
    q_in: Any,
    dt: Any,
    prm: SE3KalmanParams,
    dz_p: Any,
    dz_q: Any,
    mp: Any,
    mq: Any,
    xp: Any,
) -> tuple[Any, Any, Any]:
    """Position and rotation Kalman steps of the slots ``ppfx`` / ``qpfx`` with the joint
    gate of ``prm`` (an outlier in one rejects the other); returns ``(state, positions, quaternions)``."""
    ps = lay.sl_kf(sv, ppfx, n_ch, False)
    qs = lay.sl_kf(sv, qpfx, n_ch, True)
    cp = _kf_begin_xp(p_in, dt, ps[0], ps[1], ps[4], ps[6], ps[7], prm, False, xp)
    cq = _kf_begin_xp(q_in, dt, qs[0], qs[1], qs[4], qs[6], qs[7], prm, True, xp)
    bi = mp & mq
    gp_e = xp.where(bi, cp[4] | (cq[4] & (qs[7] <= prm.resync_s)), cp[4]) if prm.joint_gate else cp[4]
    gq_e = xp.where(bi, cq[4] | (cp[4] & (ps[7] <= prm.resync_s)), cq[4]) if prm.joint_gate else cq[4]
    pst = _kf_init_xp(
        p_in,
        _kf_finish_xp(cp, dt, gp_e, ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7], prm, dz_p, False, xp)[:8],
        mp,
        prm,
        False,
        xp,
    )
    qst = _kf_init_xp(
        q_in,
        _kf_finish_xp(cq, dt, gq_e, qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7], prm, dz_q, True, xp)[:8],
        mq,
        prm,
        True,
        xp,
    )
    sv = lay.put(
        sv,
        **{f"{ppfx}_{k}": v for k, v in zip(_CV_KF_KEYS, pst, strict=True)},
        **{f"{qpfx}_{k}": v for k, v in zip(_SO3_KF_KEYS, qst, strict=True)},
    )
    return sv, pst[3], qst[3]


def make_chunked_scan(body_fn: Any, slice_end: int | None = None) -> Any:
    """A ``lax.scan`` over a fixed-size block of inputs that stops updating the state after
    the first ``n_val`` items (so streams of any length reuse one compiled block); outputs are cut to
    ``slice_end``."""
    import jax
    import jax.numpy as jnp

    def scan_blk(s0: Any, xs: Any, n_val: Any) -> tuple[Any, Any]:
        def step_s(carry: tuple[Any, Any], x_i: Any) -> tuple[tuple[Any, Any], Any]:
            sv_n, out_n = body_fn(carry[0], x_i)
            return (
                jax.tree.map(lambda a, b: jnp.where(carry[1] < n_val, a, b), sv_n, carry[0]),
                carry[1] + jnp.int32(1),
            ), (out_n if slice_end is None else out_n[:slice_end])

        (sv_e, _), outs_b = jax.lax.scan(step_s, (s0, jnp.int32(0)), xs)
        return sv_e, outs_b

    return jax.jit(scan_blk)


__all__ = [
    "CausalCVKalmanFilter",
    "CausalJointLimiter",
    "CausalPoseFilter",
    "CausalPositionGate",
    "CausalSE3KalmanFilter",
    "CausalSO3ESKF",
    "CausalSO3Filter",
    "FlatLayout",
    "HAND_KEYPOINT_KALMAN",
    "OneEuroFilter",
    "SE3KalmanParams",
    "flat_euro_step_xp",
    "flat_kf_step_xp",
    "flat_se3_kf_step_xp",
    "flat_so3_euro_step_xp",
    "joint_limiter_step_xp",
    "lowpass_alpha",
    "make_chunked_scan",
    "pos_gate_step_xp",
    "quat_conj_xp",
    "quat_exp_xp",
    "quat_log_xp",
    "quat_mul_xp",
    "quat_norm_xp",
    "quat_slerp_step",
    "quat_slerp_xp",
    "rot_gate_step_xp",
    "soft_deadzone_gain",
]
