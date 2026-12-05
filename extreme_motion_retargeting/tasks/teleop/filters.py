"""Strictly causal streaming filters for positions, SO(3) orientations, poses, and joints."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from extreme_motion_retargeting.tasks.teleop.types import Pose, normalize_quat_wxyz


def lowpass_alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Discrete first-order RC smoothing factor in (0, 1) from cutoff frequency (Hz) and step dt (s)."""
    if dt <= 0.0 or not math.isfinite(dt):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    fc = np.asarray(cutoff_hz, dtype=np.float64)
    if np.any(fc <= 0.0) or not np.all(np.isfinite(fc)):
        raise ValueError("cutoff_hz must be finite and > 0")
    r = 2.0 * math.pi * fc * dt
    alpha = r / (1.0 + r)
    return float(alpha) if np.ndim(cutoff_hz) == 0 else alpha


def _quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_exp(rotvec: np.ndarray) -> np.ndarray:
    theta2 = np.sum(rotvec * rotvec, axis=-1, keepdims=True)
    small = theta2 < 1e-12
    theta = np.sqrt(np.where(small, 1.0, theta2))
    half_sinc = np.where(small, 0.5 - theta2 / 48.0, np.sin(0.5 * theta) / theta)
    cos_half = np.where(small, 1.0 - theta2 / 8.0, np.cos(0.5 * theta))
    return np.concatenate([cos_half, half_sinc * rotvec], axis=-1)


def _quat_log_shortest(q: np.ndarray) -> np.ndarray:
    """Principal rotation vector in [-pi, pi] of unit wxyz quaternion(s) already hemisphere-aligned (w >= 0)."""
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0)
    qp = q * sign
    v = qp[..., 1:]
    s2 = np.sum(v * v, axis=-1, keepdims=True)
    small = s2 < 1e-16
    s = np.sqrt(np.where(small, 1.0, s2))
    w = np.clip(qp[..., :1], -1.0, 1.0)
    scale = np.where(small, 2.0 / np.maximum(w, 0.5), 2.0 * np.arctan2(s, w) / s)
    return scale * v


def quat_slerp_step(q_prev: np.ndarray, q_target: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Geodesic step along SO(3) from q_prev toward q_target by fraction alpha in [0, 1], preserving hemisphere."""
    q0 = normalize_quat_wxyz(q_prev)
    q1 = normalize_quat_wxyz(q_target)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = np.where(dot < 0.0, -q1, q1)
    delta = _quat_log_shortest(_quat_mul(_quat_conj(q0), q1_aligned))
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim < delta.ndim:
        a = a[..., None]
    q_next = normalize_quat_wxyz(_quat_mul(q0, _quat_exp(a * delta)))
    keep_sign = np.where(np.sum(q0 * q_next, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    return q_next * keep_sign


def _check_deadzone(deadzone: tuple[float, float] | None, name: str) -> tuple[float, float] | None:
    if deadzone is None:
        return None
    inner, outer = (float(v) for v in deadzone)
    if not (0.0 <= inner < outer < math.inf):
        raise ValueError(f"{name} must be (inner, outer) with 0 <= inner < outer < inf, got {deadzone}")
    return inner, outer


def soft_deadzone_gain(dist: np.ndarray, inner: float, outer: float) -> np.ndarray:
    """Fraction in [0, 1] of a deviation ``dist`` an output follows: 0 up to ``inner``, 1 from ``outer`` on,
    smoothstep between, so ``dist * gain`` rises monotonically and a held output never lags more than ``outer``."""
    u = np.clip((np.asarray(dist, dtype=np.float64) - inner) / (outer - inner), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _apply_so3_deadzone(q_out: np.ndarray, q_filt: np.ndarray, deadzone_rad: tuple[float, float]) -> np.ndarray:
    dot = np.sum(q_out * q_filt, axis=-1, keepdims=True)
    gain = soft_deadzone_gain(2.0 * np.arccos(np.clip(np.abs(dot[..., 0]), 0.0, 1.0)), *deadzone_rad)
    followed = np.where(dot < 0.0, -q_filt, q_filt)
    if np.any((gain > 0.0) & (gain < 1.0)):
        followed = np.where(gain[..., None] < 1.0, quat_slerp_step(q_out, q_filt, gain), followed)
    return np.where(gain[..., None] > 0.0, followed, q_out)


class OneEuroFilter:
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
        if min_cutoff_hz <= 0.0 or not math.isfinite(min_cutoff_hz):
            raise ValueError("min_cutoff_hz must be finite and > 0")
        if beta < 0.0 or not math.isfinite(beta):
            raise ValueError("beta must be finite and >= 0")
        if d_cutoff_hz <= 0.0 or not math.isfinite(d_cutoff_hz):
            raise ValueError("d_cutoff_hz must be finite and > 0")
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self.isotropic = bool(isotropic)
        self.deadzone = _check_deadzone(deadzone, "deadzone")
        self._x_filt: np.ndarray | None = None
        self._x_raw: np.ndarray | None = None
        self._dx_filt: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def reset(self, x0: np.ndarray | None = None) -> None:
        if x0 is None:
            self._x_filt = None
            self._x_raw = None
            self._dx_filt = None
            self._y = None
            return
        arr = np.array(x0, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x0 must be finite")
        if self.isotropic and arr.ndim == 0:
            raise ValueError("an isotropic OneEuroFilter needs inputs with a last (point) axis")
        self._x_filt = arr
        self._x_raw = arr.copy()
        self._dx_filt = np.zeros_like(arr)
        self._y = arr.copy()

    def _speed(self, v: np.ndarray) -> np.ndarray:
        return np.linalg.norm(v, axis=-1, keepdims=True) if self.isotropic else np.abs(v)

    def step(self, x: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("input x must be finite")
        if self._x_filt is None:
            self.reset(arr)
            assert self._x_filt is not None
            return self._x_filt.copy()
        if arr.shape != self._x_filt.shape:
            raise ValueError(f"shape mismatch: expected {self._x_filt.shape}, got {arr.shape}")
        assert self._x_raw is not None and self._dx_filt is not None
        dx_raw = (arr - self._x_raw) / dt
        alpha_d = float(lowpass_alpha(self.d_cutoff_hz, dt))
        self._dx_filt = alpha_d * dx_raw + (1.0 - alpha_d) * self._dx_filt
        cutoff = self.min_cutoff_hz + self.beta * self._speed(self._dx_filt)
        alpha = lowpass_alpha(cutoff, dt)
        self._x_filt = alpha * arr + (1.0 - alpha) * self._x_filt
        self._x_raw = arr.copy()
        if self.deadzone is None:
            return self._x_filt.copy()
        assert self._y is not None
        dev = self._x_filt - self._y
        self._y = self._y + soft_deadzone_gain(self._speed(dev), *self.deadzone) * dev
        return self._y.copy()


class CausalSO3Filter:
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
        if min_cutoff_hz <= 0.0 or not math.isfinite(min_cutoff_hz):
            raise ValueError("min_cutoff_hz must be finite and > 0")
        if beta < 0.0 or not math.isfinite(beta):
            raise ValueError("beta must be finite and >= 0")
        if d_cutoff_hz <= 0.0 or not math.isfinite(d_cutoff_hz):
            raise ValueError("d_cutoff_hz must be finite and > 0")
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self.deadzone_rad = _check_deadzone(deadzone_rad, "deadzone_rad")
        self._q_filt: np.ndarray | None = None
        self._q_raw: np.ndarray | None = None
        self._omega_filt: np.ndarray | None = None
        self._q_out: np.ndarray | None = None

    def reset(self, q0: np.ndarray | None = None) -> None:
        if q0 is None:
            self._q_filt = None
            self._q_raw = None
            self._omega_filt = None
            self._q_out = None
            return
        qn = normalize_quat_wxyz(q0)
        self._q_filt = qn
        self._q_raw = qn.copy()
        self._omega_filt = np.zeros(qn.shape[:-1] + (3,), dtype=np.float64)
        self._q_out = qn.copy()

    def step(self, q: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        qn = normalize_quat_wxyz(q)
        if self._q_filt is None:
            self.reset(qn)
            assert self._q_filt is not None
            return self._q_filt.copy()
        if qn.shape != self._q_filt.shape:
            raise ValueError(f"shape mismatch: expected {self._q_filt.shape}, got {qn.shape}")
        assert self._q_raw is not None and self._omega_filt is not None
        dot_raw = np.sum(self._q_raw * qn, axis=-1, keepdims=True)
        qn_raw_aligned = np.where(dot_raw < 0.0, -qn, qn)
        omega_raw = _quat_log_shortest(_quat_mul(_quat_conj(self._q_raw), qn_raw_aligned)) / dt
        alpha_d = float(lowpass_alpha(self.d_cutoff_hz, dt))
        self._omega_filt = alpha_d * omega_raw + (1.0 - alpha_d) * self._omega_filt
        speed = np.linalg.norm(self._omega_filt, axis=-1)
        cutoff = self.min_cutoff_hz + self.beta * speed
        alpha = lowpass_alpha(cutoff, dt)
        self._q_filt = quat_slerp_step(self._q_filt, qn, alpha)
        self._q_raw = qn_raw_aligned
        if self.deadzone_rad is None:
            return self._q_filt.copy()
        assert self._q_out is not None
        self._q_out = _apply_so3_deadzone(self._q_out, self._q_filt, self.deadzone_rad)
        return self._q_out.copy()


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
        if pose0 is None:
            self.pos_filter.reset()
            self.rot_filter.reset()
        elif isinstance(pose0, Pose):
            self.pos_filter.reset(pose0.pos)
            self.rot_filter.reset(pose0.quat_wxyz)
        else:
            arr = np.asarray(pose0, dtype=np.float64)
            if arr.shape[-1] != 7:
                raise ValueError(f"pose array must have last dim 7, got {arr.shape}")
            self.pos_filter.reset(arr[..., :3])
            self.rot_filter.reset(arr[..., 3:7])

    def step(self, pose: Pose, dt: float) -> Pose:
        return Pose(self.pos_filter.step(pose.pos, dt), self.rot_filter.step(pose.quat_wxyz, dt))

    def step_array(self, poses_vec7: np.ndarray, dt: float) -> np.ndarray:
        arr = np.asarray(poses_vec7, dtype=np.float64)
        if arr.shape[-1] != 7:
            raise ValueError(f"poses_vec7 must have last dim 7, got {arr.shape}")
        p = self.pos_filter.step(arr[..., :3], dt)
        q = self.rot_filter.step(arr[..., 3:7], dt)
        return np.concatenate([p, q], axis=-1)


class CausalPositionGate:
    """Causal innovation gate for point tracks of shape (..., 3) against impulsive tracker glitches.

    A sample further than ``max_innovation`` from both the point's last output (it stopped) and that output
    moved on at the point's velocity (it kept going) is replaced by the latter, leaving the velocity unchanged,
    for at most ``hold_s`` seconds; after that the sample is accepted as the new truth, moving at the velocity of
    the last two raw samples (true for a fast move and for a held offset alike). ``speed_gain`` widens the gate
    by that fraction of the point's last step, since a fast point can turn further in one sample. Run it before
    any filter that differentiates its input, so a spike never opens the filter's bandwidth."""

    def __init__(self, max_innovation: float, hold_s: float, speed_gain: float = 0.0) -> None:
        if not 0.0 < max_innovation < math.inf:
            raise ValueError("max_innovation must be finite and > 0")
        if not 0.0 <= hold_s < math.inf:
            raise ValueError("hold_s must be finite and >= 0")
        if not 0.0 <= speed_gain < math.inf:
            raise ValueError("speed_gain must be finite and >= 0")
        self.max_innovation = float(max_innovation)
        self.hold_s = float(hold_s)
        self.speed_gain = float(speed_gain)
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._x_raw: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._held: np.ndarray | None = None
        self.rejected: np.ndarray | None = None

    def step(self, x: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("input x must be finite with a last (point) axis")
        if self._x is None or arr.shape != self._x.shape:
            self._x = arr.copy()
            self._x_raw = arr.copy()
            self._v = np.zeros_like(arr)
            self._held = np.zeros(arr.shape[:-1])
            self.rejected = np.zeros(arr.shape[:-1], dtype=bool)
            return self._x.copy()
        assert self._x_raw is not None and self._v is not None and self._held is not None
        pred = self._x + self._v * dt
        innovation = np.minimum(np.linalg.norm(arr - pred, axis=-1), np.linalg.norm(arr - self._x, axis=-1))
        outlier = innovation > self.max_innovation + self.speed_gain * dt * np.linalg.norm(self._v, axis=-1)
        held = self._held + dt
        reject = outlier & (held <= self.hold_s)
        out = np.where(reject[..., None], pred, arr)
        v_raw = (arr - self._x_raw) / dt
        self._v = np.where(reject[..., None], self._v, np.where(outlier[..., None], v_raw, (out - self._x) / dt))
        self._held = np.where(reject, held, 0.0)
        self._x = out
        self._x_raw = arr.copy()
        self.rejected = reject
        return out.copy()


def _check_positive(name: str, value: float) -> None:
    if not (value > 0.0 and math.isfinite(value)):
        raise ValueError(f"{name} must be finite and > 0, got {value}")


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
        for name in (
            "pos_meas_std",
            "pos_accel_std",
            "rot_meas_std",
            "rot_accel_std",
            "adapt_tau_s",
            "resync_s",
            "rot_resync_s",
        ):
            _check_positive(name, getattr(self, name))
        if not self.pos_accel_std_max >= self.pos_accel_std or not self.rot_accel_std_max >= self.rot_accel_std:
            raise ValueError("*_accel_std_max must be >= *_accel_std")
        if min(self.adapt_bias_sigma, self.adapt_jump_sigma, self.adapt_gain) < 0.0:
            raise ValueError("adapt_bias_sigma, adapt_jump_sigma and adapt_gain must be >= 0")
        if self.huber_k is not None:
            _check_positive("huber_k", self.huber_k)
        for name in ("pos_gate_sigma", "rot_gate_sigma", "rot_gate_rad"):
            if getattr(self, name) is not None:
                _check_positive(name, getattr(self, name))

    def pos_scaled(self, scale: float) -> SE3KalmanParams:
        """The same filter for positions given in units ``scale`` times smaller than metres (e.g. 100 for cm)."""
        _check_positive("scale", scale)
        return replace(
            self,
            pos_meas_std=self.pos_meas_std * scale,
            pos_accel_std=self.pos_accel_std * scale,
            pos_accel_std_max=self.pos_accel_std_max * scale,
        )


HAND_KEYPOINT_KALMAN = SE3KalmanParams(pos_gate_sigma=7.0)
"""Kalman tuning for hand keypoints (``DexterousTeleopConfig.input_kalman``). A keypoint has no orientation whose flip
gives a glitch away, so the position gate is tight: on eight GRAB clips (2246 frames at 30 Hz, 3 mm noise) no real
wrist or wrist-relative keypoint innovation exceeds 6.2 sigma, while a 5 cm fingertip jump lands at 7 to 11 sigma."""


class _AdaptiveCVCovariance:
    """Covariance, process-noise adaptation and gating of a constant-velocity Kalman filter.

    Each point carries a ``D``-dimensional value and velocity whose axes share one 2x2 covariance
    ``[[P_pp, P_pv], [P_pv, P_vv]]`` (isotropic noise), so a step is a handful of vectorised scalar operations.
    Prediction uses the discrete white-noise acceleration model of variance ``sigma_a^2``; the part of ``sigma_a^2``
    added by the adaptation takes the continuous white-noise shape."""

    def __init__(
        self,
        meas_std: float,
        accel_std: float,
        accel_std_max: float,
        gate_sigma: float | None,
        params: SE3KalmanParams,
        resync_s: float,
        gate_abs: float | None = None,
    ) -> None:
        _check_positive("meas_std", meas_std)
        _check_positive("accel_std", accel_std)
        if not accel_std_max >= accel_std:
            raise ValueError("accel_std_max must be >= accel_std")
        self.meas_var = float(meas_std) ** 2
        self.accel_var = float(accel_std) ** 2
        self.accel_var_max = float(accel_std_max) ** 2
        self.gate_sigma = gate_sigma
        self.gate_abs = gate_abs
        self.resync_s = float(resync_s)
        self.params = params
        self._init_vel_var = (0.03 * float(accel_std_max)) ** 2
        self._cov: np.ndarray | None = None
        self._bias = np.zeros(0)
        self._sa2 = np.zeros(0)
        self._rejected_s = np.zeros(0)
        self._resynced = np.zeros(0, dtype=bool)

    def _reset_cov(self, lead_shape: tuple[int, ...], dim: int) -> None:
        cov = np.zeros(lead_shape + (3,), dtype=np.float64)
        cov[..., 0] = self.meas_var
        cov[..., 2] = self._init_vel_var
        self._cov = cov
        self._bias = np.zeros(lead_shape + (dim,), dtype=np.float64)
        self._sa2 = np.full(lead_shape, self.accel_var, dtype=np.float64)
        self._rejected_s = np.zeros(lead_shape, dtype=np.float64)
        self._resynced = np.zeros(lead_shape, dtype=bool)

    @property
    def rejected(self) -> np.ndarray:
        """Per point: the last measurement was rejected by the gate."""
        return self._rejected_s > 0.0

    @property
    def resynced(self) -> np.ndarray:
        """Per point: the last step re-synced after a persistent rejection."""
        return self._resynced.copy()

    def _distance(self, y: np.ndarray, dt: float) -> np.ndarray:
        """Mahalanobis distance of innovation ``y`` (..., D) under the prediction with the last process noise, made
        over the time since the last accepted measurement (the covariance is not propagated while coasting)."""
        assert self._cov is not None
        cov = self._cov
        span = dt + self._rejected_s
        span2 = span * span
        pp = cov[..., 0] + 2.0 * span * cov[..., 1] + span2 * cov[..., 2]
        s_prior = pp + self._sa2 * (0.25 * span2 * span2) + self.meas_var
        return np.sqrt(np.sum(y * y, axis=-1) / s_prior)

    def _gate(self, dist: np.ndarray, y: np.ndarray) -> np.ndarray:
        gated = np.zeros(dist.shape, dtype=bool) if self.gate_sigma is None else dist > self.gate_sigma
        if self.gate_abs is not None:
            gated |= np.sum(y * y, axis=-1) > self.gate_abs**2
        return gated

    def _update(
        self, y: np.ndarray, dist: np.ndarray, dt: float, gated: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict the covariance over ``dt`` with the innovation-adapted process noise and fold in ``y`` (..., D).

        Points in ``gated`` coast: their covariance, bias and process noise are kept so the gate does not widen, and
        the next accepted measurement is folded in with the covariance predicted over the whole gap. Returns per-point
        gains ``(k_pos, k_vel)`` (zero where gated) and the mask of points whose rejection outlasted ``resync_s``
        (their filter state is re-initialised)."""
        assert self._cov is not None
        prm = self.params
        cov = self._cov
        dim = y.shape[-1]
        span = dt + self._rejected_s
        span2 = span * span
        span4 = span2 * span2
        pp = cov[..., 0] + 2.0 * span * cov[..., 1] + span2 * cov[..., 2]
        pv = cov[..., 1] + span * cov[..., 2]
        vv = cov[..., 2]
        s_prior = pp + self._sa2 * (0.25 * span4) + self.meas_var
        if prm.huber_k is None:
            weight = np.ones_like(dist)
        else:
            weight = np.minimum(1.0, prm.huber_k / np.maximum(dist, 1e-300))

        beta = 1.0 - math.exp(-dt / prm.adapt_tau_s)
        bias = np.where(gated[..., None], self._bias, (1.0 - beta) * self._bias + beta * weight[..., None] * y)
        excess = np.maximum(
            np.sum(bias * bias, axis=-1) / dim - prm.adapt_bias_sigma**2 * s_prior * beta / (2.0 - beta),
            weight * np.sum(y * y, axis=-1) / dim - prm.adapt_jump_sigma**2 * s_prior,
        )
        sa2 = np.minimum(self.accel_var + prm.adapt_gain * 4.0 * np.maximum(excess, 0.0) / span4, self.accel_var_max)
        extra = sa2 - self.accel_var
        pp = pp + sa2 * (0.25 * span4)
        pv = pv + (self.accel_var * 0.5 + extra * 0.375) * span2 * span
        vv = vv + (self.accel_var + extra * 0.75) * span2
        s = pp + self.meas_var / weight
        k_pos = np.where(gated, 0.0, pp / s)
        k_vel = np.where(gated, 0.0, pv / s)

        post = np.stack([(1.0 - k_pos) * pp, (1.0 - k_pos) * pv, vv - k_vel * pv], axis=-1)
        self._cov = np.where(gated[..., None], cov, post)
        self._bias = bias
        self._sa2 = np.where(gated, self._sa2, sa2)
        self._rejected_s = np.where(gated, self._rejected_s + dt, 0.0)
        resync = self._rejected_s > self.resync_s
        if np.any(resync):
            self._cov[resync] = (self.meas_var, 0.0, self._init_vel_var)
            self._bias[resync] = 0.0
            self._sa2[resync] = self.accel_var
            self._rejected_s[resync] = 0.0
        self._resynced = resync
        return k_pos, k_vel, resync


class CausalCVKalmanFilter(_AdaptiveCVCovariance):
    """Causal adaptive constant-velocity Kalman filter on R^D for arrays of shape (..., D).

    State per point is ``[value, velocity]`` with transition ``x += v * dt``, so a constant-velocity ramp is tracked
    without steady-state lag; process noise grows with the innovation (see ``SE3KalmanParams``), and a gated outlier
    leaves the state on its prediction. An optional output ``deadzone`` ``(inner, outer)`` removes residual
    stationary micro-tremor without biasing the internal Kalman state."""

    def __init__(
        self,
        params: SE3KalmanParams | None = None,
        *,
        deadzone: tuple[float, float] | None = None,
    ) -> None:
        p = SE3KalmanParams() if params is None else params
        super().__init__(p.pos_meas_std, p.pos_accel_std, p.pos_accel_std_max, p.pos_gate_sigma, p, p.resync_s)
        self.deadzone = _check_deadzone(deadzone, "deadzone")
        self._x: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._last_rejected: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def reset(self, x0: np.ndarray | None = None) -> None:
        if x0 is None:
            self._x = None
            self._v = None
            self._cov = None
            self._y = None
            self._resynced = np.zeros(0, dtype=bool)
            return
        arr = np.array(x0, dtype=np.float64, copy=True)
        if arr.ndim == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("x0 must be a finite array of shape (..., D)")
        self._x = arr
        self._v = np.zeros_like(arr)
        self._last_rejected = arr.copy()
        self._y = arr.copy()
        self._reset_cov(arr.shape[:-1], arr.shape[-1])

    @property
    def velocity(self) -> np.ndarray | None:
        return None if self._v is None else self._v.copy()

    def _begin(self, x: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Validate a measurement and return ``(measurement, prediction, innovation)``, or None if it initialised."""
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("input x must be finite")
        if self._x is None:
            self.reset(arr)
            return None
        if arr.shape != self._x.shape:
            raise ValueError(f"shape mismatch: expected {self._x.shape}, got {arr.shape}")
        assert self._v is not None
        pred = self._x + self._v * dt
        return arr, pred, arr - pred

    def _finish(
        self, ctx: tuple[np.ndarray, np.ndarray, np.ndarray], dt: float, dist: np.ndarray, gated: np.ndarray
    ) -> np.ndarray:
        arr, pred, y = ctx
        assert self._v is not None and self._last_rejected is not None
        k_pos, k_vel, resync = self._update(y, dist, dt, gated)
        x_new = pred + k_pos[..., None] * y
        v_new = self._v + k_vel[..., None] * y
        if np.any(resync):
            x_new = np.where(resync[..., None], arr, x_new)
            v_new = np.where(resync[..., None], (arr - self._last_rejected) / dt, v_new)
        self._last_rejected = np.where(gated[..., None], arr, self._last_rejected)
        self._x = x_new
        self._v = v_new
        if self.deadzone is None:
            return self._x.copy()
        assert self._y is not None
        dev = self._x - self._y
        y_next = self._y + soft_deadzone_gain(np.linalg.norm(dev, axis=-1, keepdims=True), *self.deadzone) * dev
        if np.any(resync):
            y_next = np.where(resync[..., None], self._x, y_next)
        self._y = y_next
        return self._y.copy()

    def step(self, x: np.ndarray, dt: float) -> np.ndarray:
        ctx = self._begin(x, dt)
        if ctx is None:
            assert self._x is not None
            return self._x.copy()
        dist = self._distance(ctx[2], dt)
        return self._finish(ctx, dt, dist, self._gate(dist, ctx[2]))


class CausalSO3ESKF(_AdaptiveCVCovariance):
    """Causal adaptive error-state Kalman filter on SO(3) for wxyz quaternions of shape (..., 4).

    State per rotation is ``(q, omega)`` with body-frame angular velocity; the prediction is the geodesic
    ``q * exp(omega * dt)`` and the update is made in the tangent space at the prediction, so the antipodal
    quaternion ``-q`` is the same measurement and a constant-rate spin is tracked without steady-state lag.
    An optional output ``deadzone_rad`` ``(inner, outer)`` holds stationary micro-jitter without biasing state."""

    def __init__(
        self,
        params: SE3KalmanParams | None = None,
        *,
        deadzone_rad: tuple[float, float] | None = None,
    ) -> None:
        p = SE3KalmanParams() if params is None else params
        super().__init__(
            p.rot_meas_std, p.rot_accel_std, p.rot_accel_std_max, p.rot_gate_sigma, p, p.rot_resync_s, p.rot_gate_rad
        )
        self.deadzone_rad = _check_deadzone(deadzone_rad, "deadzone_rad")
        self._q: np.ndarray | None = None
        self._omega: np.ndarray | None = None
        self._last_rejected: np.ndarray | None = None
        self._q_out: np.ndarray | None = None

    def reset(self, q0: np.ndarray | None = None) -> None:
        if q0 is None:
            self._q = None
            self._omega = None
            self._cov = None
            self._q_out = None
            self._resynced = np.zeros(0, dtype=bool)
            return
        qn = normalize_quat_wxyz(q0)
        self._q = qn
        self._omega = np.zeros(qn.shape[:-1] + (3,), dtype=np.float64)
        self._last_rejected = qn.copy()
        self._q_out = qn.copy()
        self._reset_cov(qn.shape[:-1], 3)

    @property
    def angular_velocity(self) -> np.ndarray | None:
        return None if self._omega is None else self._omega.copy()

    def _begin(self, q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Validate a measurement and return ``(aligned measurement, prediction, tangent innovation)``, or None if
        it initialised."""
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        qn = normalize_quat_wxyz(q)
        if self._q is None:
            self.reset(qn)
            return None
        if qn.shape != self._q.shape:
            raise ValueError(f"shape mismatch: expected {self._q.shape}, got {qn.shape}")
        assert self._omega is not None
        q_pred = normalize_quat_wxyz(_quat_mul(self._q, _quat_exp(self._omega * dt)))
        q_meas = np.where(np.sum(q_pred * qn, axis=-1, keepdims=True) < 0.0, -qn, qn)
        return q_meas, q_pred, _quat_log_shortest(_quat_mul(_quat_conj(q_pred), q_meas))

    def _finish(
        self, ctx: tuple[np.ndarray, np.ndarray, np.ndarray], dt: float, dist: np.ndarray, gated: np.ndarray
    ) -> np.ndarray:
        q_meas, q_pred, y = ctx
        assert self._omega is not None and self._last_rejected is not None
        k_pos, k_vel, resync = self._update(y, dist, dt, gated)
        q_new = normalize_quat_wxyz(_quat_mul(q_pred, _quat_exp(k_pos[..., None] * y)))
        omega_new = self._omega + k_vel[..., None] * y
        if np.any(resync):
            omega_sync = _quat_log_shortest(_quat_mul(_quat_conj(self._last_rejected), q_meas)) / dt
            q_new = np.where(resync[..., None], q_meas, q_new)
            omega_new = np.where(resync[..., None], omega_sync, omega_new)
        self._last_rejected = np.where(gated[..., None], q_meas, self._last_rejected)
        self._q = q_new
        self._omega = omega_new
        if self.deadzone_rad is None:
            return self._q.copy()
        assert self._q_out is not None
        q_out = _apply_so3_deadzone(self._q_out, self._q, self.deadzone_rad)
        if np.any(resync):
            q_out = np.where(resync[..., None], self._q, q_out)
        self._q_out = q_out
        return self._q_out.copy()

    def step(self, q: np.ndarray, dt: float) -> np.ndarray:
        ctx = self._begin(q, dt)
        if ctx is None:
            assert self._q is not None
            return self._q.copy()
        dist = self._distance(ctx[2], dt)
        return self._finish(ctx, dt, dist, self._gate(dist, ctx[2]))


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
        self.pos_filter = CausalCVKalmanFilter(self.params, deadzone=pos_deadzone)  # type: ignore[assignment]
        self.rot_filter = CausalSO3ESKF(self.params, deadzone_rad=rot_deadzone_rad)  # type: ignore[assignment]

    def _step_pq(self, pos: np.ndarray, quat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        pf, rf = self.pos_filter, self.rot_filter
        assert isinstance(pf, CausalCVKalmanFilter) and isinstance(rf, CausalSO3ESKF)
        if not self.params.joint_gate:
            return pf.step(pos, dt), rf.step(quat, dt)
        cp = pf._begin(pos, dt)
        cq = rf._begin(quat, dt)
        if cp is None or cq is None:
            pf.reset(pos)
            rf.reset(quat)
            assert pf._x is not None and rf._q is not None
            return pf._x.copy(), rf._q.copy()
        dp = pf._distance(cp[2], dt)
        dq = rf._distance(cq[2], dt)
        gp, gq = pf._gate(dp, cp[2]), rf._gate(dq, cq[2])
        window = self.params.resync_s
        gated_p = gp | (gq & (rf._rejected_s <= window))
        gated_q = gq | (gp & (pf._rejected_s <= window))
        return pf._finish(cp, dt, dp, gated_p), rf._finish(cq, dt, dq, gated_q)

    def step(self, pose: Pose, dt: float) -> Pose:
        p, q = self._step_pq(pose.pos, pose.quat_wxyz, dt)
        return Pose(p, q)

    def step_array(self, poses_vec7: np.ndarray, dt: float) -> np.ndarray:
        arr = np.asarray(poses_vec7, dtype=np.float64)
        if arr.shape[-1] != 7:
            raise ValueError(f"poses_vec7 must have last dim 7, got {arr.shape}")
        p, q = self._step_pq(arr[..., :3], arr[..., 3:7], dt)
        return np.concatenate([p, q], axis=-1)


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
        vmax = np.asarray(vel_max, dtype=np.float64)
        if np.any(vmax <= 0.0) or not np.all(np.isfinite(vmax)):
            raise ValueError("vel_max must be finite and > 0")
        self.vel_max = vmax.copy()
        if acc_max is not None:
            amax = np.asarray(acc_max, dtype=np.float64)
            if np.any(amax <= 0.0) or not np.all(np.isfinite(amax)):
                raise ValueError("acc_max must be finite and > 0")
            self.acc_max: np.ndarray | None = amax.copy()
        else:
            self.acc_max = None
        self.q_min = None if q_min is None else np.asarray(q_min, dtype=np.float64).copy()
        self.q_max = None if q_max is None else np.asarray(q_max, dtype=np.float64).copy()
        if self.q_min is not None and self.q_max is not None and np.any(self.q_min > self.q_max):
            raise ValueError("q_min must be <= q_max")
        self.isotropic = bool(isotropic)
        if self.isotropic and (self.vel_max.ndim > 0 or (self.acc_max is not None and self.acc_max.ndim > 0)):
            raise ValueError("isotropic CausalJointLimiter requires scalar vel_max and acc_max")
        self._q: np.ndarray | None = None
        self._v: np.ndarray | None = None

    def _clamp_pos(self, q: np.ndarray) -> np.ndarray:
        out = q
        if self.q_min is not None:
            out = np.maximum(out, self.q_min)
        if self.q_max is not None:
            out = np.minimum(out, self.q_max)
        return out

    def reset(self, q0: np.ndarray | None = None) -> None:
        if q0 is None:
            self._q = None
            self._v = None
            return
        arr = np.asarray(q0, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("q0 must be finite")
        self._q = self._clamp_pos(arr.copy())
        self._v = np.zeros_like(self._q)

    @property
    def velocity(self) -> np.ndarray | None:
        return None if self._v is None else self._v.copy()

    def step(self, q_target: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        target = np.asarray(q_target, dtype=np.float64)
        if not np.all(np.isfinite(target)):
            raise ValueError("q_target must be finite")
        target = self._clamp_pos(target)
        if self._q is None:
            self.reset(target)
            assert self._q is not None
            return self._q.copy()
        if target.shape != self._q.shape:
            raise ValueError(f"shape mismatch: expected {self._q.shape}, got {target.shape}")
        assert self._v is not None
        v = (target - self._q) / dt
        if self.isotropic:
            if self.acc_max is not None:
                dv_max = float(self.acc_max) * dt
                dv = v - self._v
                dv_norm = np.linalg.norm(dv, axis=-1, keepdims=True)
                v = np.where(dv_norm > dv_max, self._v + dv * (dv_max / np.maximum(dv_norm, 1e-300)), v)
            v_lim = float(self.vel_max)
            v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
            v = np.where(v_norm > v_lim, v * (v_lim / np.maximum(v_norm, 1e-300)), v)
        else:
            vmax = np.broadcast_to(self.vel_max, target.shape)
            if self.acc_max is not None:
                amax = np.broadcast_to(self.acc_max, target.shape)
                dv = amax * dt
                v = np.clip(v, self._v - dv, self._v + dv)
            v = np.clip(v, -vmax, vmax)
        q_next = self._clamp_pos(self._q + v * dt)
        self._v = (q_next - self._q) / dt
        self._q = q_next
        return self._q.copy()


__all__ = [
    "CausalCVKalmanFilter",
    "CausalJointLimiter",
    "CausalPoseFilter",
    "CausalPositionGate",
    "CausalSE3KalmanFilter",
    "CausalSO3ESKF",
    "CausalSO3Filter",
    "HAND_KEYPOINT_KALMAN",
    "OneEuroFilter",
    "SE3KalmanParams",
    "lowpass_alpha",
    "quat_slerp_step",
    "soft_deadzone_gain",
]
