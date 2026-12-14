"""Streaming Anchor 1 frontends: single-thread body H'_5 and dual-thread G1 + BrainCo Revo2 teleop."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from emr.tasks.teleop.anchor1.calibration import (
    Anchor1SparseMapper,
    Anchor1VR5Mapper,
    load_anchor1_scaler_json,
)
from emr.tasks.teleop.anchor1.common import (
    ANCHOR1_FPS,
    ANCHOR1_REVO2_UPPER_LIMITS,
    revo2_joints_to_anchor1_slots,
    select_anchor1_vr5,
)
from emr.tasks.teleop.anchor1.protocol import (
    Anchor1CausalWindow,
    Anchor1ZMQPublisher,
    pack_anchor1_v5_window,
)
from emr.tasks.teleop.filters import (
    CausalPoseFilter,
    CausalSE3KalmanFilter,
    SE3KalmanParams,
)
from emr.tasks.teleop.types import (
    Anchor5Frame,
    FullBodyFrame,
    HandTeleopFrame,
    LatencyStats,
)

if TYPE_CHECKING:
    from emr.human.body import HumanMotion
    from emr.tasks.teleop.dexterous import DexterousTeleopRetargeter


@dataclass
class Anchor1StepResult:
    """Single-step output of :class:`Anchor1SparseTeleop` or :class:`Anchor1WholeBodyTeleop`."""

    vr5_pos: np.ndarray
    vr5_quat_wxyz: np.ndarray
    frame_index: int
    window_ready: bool
    packet: bytes | None
    latency_ms: float
    h_prime_pos: np.ndarray | None = None
    h_prime_quat_wxyz: np.ndarray | None = None
    left_hand_revo2: np.ndarray | None = None
    right_hand_revo2: np.ndarray | None = None
    hand_stale: bool = False
    hand_sequence: int = -1


DenoiseMode = Literal["none", "kalman", "one_euro"]


def _coerce_mapper(
    mapper: Anchor1SparseMapper | Anchor1VR5Mapper | Mapping[str, Any] | None,
) -> Anchor1SparseMapper | Anchor1VR5Mapper | None:
    if mapper is None or isinstance(mapper, (Anchor1SparseMapper, Anchor1VR5Mapper)):
        return mapper
    if mapper.get("calibration_level") == "L3_vr5":
        return Anchor1VR5Mapper(mapper)
    return Anchor1SparseMapper(mapper)


class Anchor1SparseTeleop:
    """Pure-NumPy 50 Hz causal ``H -> H'_5`` streaming frontend for Anchor 1.

    Accepts either full-body frames (:class:`FullBodyFrame`, mapped through :class:`Anchor1SparseMapper`
    with zero online IK), raw 5-point VR frames (:class:`Anchor5Frame`, mapped through
    :class:`Anchor1VR5Mapper` when an L3 scaler is loaded), or pre-calibrated :class:`Anchor5Frame`
    inputs, applies optional causal SE(3) Kalman or One-Euro denoising with hemisphere-consistent
    quaternions, maintains the 5-frame causal window + v5 sample clock, and emits byte-compatible
    Protocol-v5 wire packets.
    """

    def __init__(
        self,
        mapper: Anchor1SparseMapper | Anchor1VR5Mapper | Mapping[str, Any] | None = None,
        *,
        fps: float = ANCHOR1_FPS,
        topic: str = "pose",
        denoise: DenoiseMode = "none",
        kalman_params: SE3KalmanParams | None = None,
        pos_deadzone_m: tuple[float, float] | None = None,
        rot_deadzone_rad: tuple[float, float] | None = None,
        include_timing: bool = True,
        enforce_hemisphere: bool = True,
        human_model: str | None = None,
        publisher: Anchor1ZMQPublisher | None = None,
    ) -> None:
        if fps <= 0.0 or not math.isfinite(fps):
            raise ValueError(f"fps must be finite and > 0, got {fps}")
        if denoise not in ("none", "kalman", "one_euro"):
            raise ValueError(f"denoise must be 'none', 'kalman', or 'one_euro', got {denoise!r}")
        self.mapper: Anchor1SparseMapper | Anchor1VR5Mapper | None = _coerce_mapper(mapper)
        self.fps = float(fps)
        self.topic = topic
        self.denoise: DenoiseMode = denoise
        self.include_timing = bool(include_timing)
        self.human_model = human_model
        self.publisher = publisher
        self._window = Anchor1CausalWindow(enforce_hemisphere=enforce_hemisphere)
        self._frame_index = 0
        self._prev_timestamp: float | None = None
        self._latencies_ms: deque[float] = deque(maxlen=4096)

        self._pose_filter: CausalPoseFilter | None = None
        if denoise == "kalman":
            self._pose_filter = CausalSE3KalmanFilter(
                kalman_params or SE3KalmanParams(),
                pos_deadzone=pos_deadzone_m or (0.0008, 0.0025),
                rot_deadzone_rad=rot_deadzone_rad or (math.radians(0.2), math.radians(0.6)),
            )
        elif denoise == "one_euro":
            self._pose_filter = CausalPoseFilter(
                pos_min_cutoff_hz=2.5,
                pos_beta=25.0,
                rot_min_cutoff_hz=2.5,
                rot_beta=10.0,
                d_cutoff_hz=10.0,
                pos_isotropic=True,
                pos_deadzone=pos_deadzone_m or (0.0008, 0.0025),
                rot_deadzone_rad=rot_deadzone_rad or (math.radians(0.2), math.radians(0.6)),
            )

    @classmethod
    def from_motion(cls, motion: HumanMotion, **kwargs: Any) -> Anchor1SparseTeleop:
        mapper = Anchor1SparseMapper.from_motion(motion)
        kwargs.setdefault("human_model", motion.human_model)
        return cls(mapper, **kwargs)

    @classmethod
    def from_scaler_json(cls, path: Path | str, **kwargs: Any) -> Anchor1SparseTeleop:
        cfg = load_anchor1_scaler_json(path)
        return cls(_coerce_mapper(cfg), **kwargs)

    def reset(self) -> None:
        self._window.clear()
        self._frame_index = 0
        self._prev_timestamp = None
        self._latencies_ms.clear()
        if self._pose_filter is not None:
            self._pose_filter.reset()

    def _resolve_dt(self, timestamp: float | None, dt: float | None) -> float:
        if dt is not None:
            if dt <= 0.0 or not math.isfinite(dt):
                raise ValueError(f"dt must be finite and > 0, got {dt}")
            step_dt = float(dt)
        elif timestamp is not None and self._prev_timestamp is not None and timestamp > self._prev_timestamp:
            step_dt = float(timestamp - self._prev_timestamp)
        else:
            step_dt = 1.0 / self.fps
        if timestamp is not None and (self._prev_timestamp is None or float(timestamp) > self._prev_timestamp):
            self._prev_timestamp = float(timestamp)
        return min(step_dt, 0.1)

    def step(
        self,
        frame: FullBodyFrame | Anchor5Frame,
        *,
        dt: float | None = None,
        source_sequence: int | None = None,
        sample_time: float | None = None,
        left_trigger: float | None = None,
        right_trigger: float | None = None,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
        pack_packet: bool = True,
    ) -> Anchor1StepResult:
        """Process one causal frame into calibrated ``H'_5`` and an optional Protocol-v5 packet."""
        t0 = time.perf_counter()
        step_dt = self._resolve_dt(frame.timestamp, dt)
        h_pos: np.ndarray | None = None
        h_quat: np.ndarray | None = None
        if isinstance(frame, FullBodyFrame):
            if not isinstance(self.mapper, Anchor1SparseMapper):
                raise RuntimeError("FullBodyFrame input requires a calibrated Anchor1SparseMapper")
            h_pos, h_quat = self.mapper.map_full_body_frame(frame, human_model=self.human_model)
            vr5_pos, vr5_quat = select_anchor1_vr5(h_pos, h_quat)
        elif isinstance(frame, Anchor5Frame):
            if isinstance(self.mapper, Anchor1VR5Mapper):
                vr5_pos, vr5_quat = self.mapper.map_anchor5_frame(frame)
            else:
                vr5_pos, vr5_quat = frame.to_vr5_arrays()
        else:
            raise TypeError(f"Expected FullBodyFrame or Anchor5Frame, got {type(frame).__name__}")

        if self._pose_filter is not None:
            pose7 = np.concatenate([vr5_pos.astype(np.float64), vr5_quat.astype(np.float64)], axis=-1)
            filt7 = self._pose_filter.step_array(pose7, step_dt)
            vr5_pos = filt7[:, :3].astype(np.float32)
            vr5_quat = filt7[:, 3:7].astype(np.float32)

        idx = self._frame_index
        self._window.append(
            vr5_pos,
            vr5_quat,
            idx,
            source_sequence=source_sequence,
            sample_time=sample_time,
            left_hand_revo2=left_hand_revo2,
            right_hand_revo2=right_hand_revo2,
        )
        self._frame_index += 1

        packet: bytes | None = None
        ready = self._window.ready
        if ready and (pack_packet or self.publisher is not None):
            pos_win, quat_win, frame_ids = self._window.arrays()
            timing = self._window.timing() if self.include_timing else None
            lh_win, rh_win = self._window.hand_arrays()
            packet = pack_anchor1_v5_window(
                pos_win,
                quat_win,
                frame_ids,
                topic=self.topic,
                timing=timing,
                left_trigger=left_trigger,
                right_trigger=right_trigger,
                left_hand_revo2=lh_win,
                right_hand_revo2=rh_win,
            )
            if self.publisher is not None:
                self.publisher.send_packet(packet)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(latency_ms)
        return Anchor1StepResult(
            vr5_pos=vr5_pos,
            vr5_quat_wxyz=vr5_quat,
            frame_index=idx,
            window_ready=ready,
            packet=packet,
            latency_ms=latency_ms,
            h_prime_pos=h_pos,
            h_prime_quat_wxyz=h_quat,
            left_hand_revo2=None if left_hand_revo2 is None else np.asarray(left_hand_revo2, dtype=np.float32),
            right_hand_revo2=None if right_hand_revo2 is None else np.asarray(right_hand_revo2, dtype=np.float32),
        )

    def latency_stats(self) -> LatencyStats:
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=0.0)


class Anchor1AsyncHandWorker:
    """Dedicated background worker thread for bimanual Revo2 hand retargeting.

    Owns the JAX :class:`DexterousTeleopRetargeter` exclusively on one worker thread so the 50 Hz
    pure-NumPy body ``H'_5`` thread is never blocked or destabilized by hand-solver spikes, cold
    restarts, or dropped/collapsed hand tracker frames. Uses a 1-slot latest-frame mailbox (never
    accumulating queue lag) and holds the last valid Revo2 slots on tracker dropouts or errors.
    """

    def __init__(
        self,
        hand_retargeter: Any,
        *,
        revo2_upper_limits: Sequence[float] = ANCHOR1_REVO2_UPPER_LIMITS,
        stale_timeout_s: float = 0.25,
        fallback_slots: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> None:
        if stale_timeout_s <= 0.0 or not math.isfinite(stale_timeout_s):
            raise ValueError(f"stale_timeout_s must be finite and > 0, got {stale_timeout_s}")
        fb = np.asarray(fallback_slots, dtype=np.float32)
        if fb.shape != (6,) or not np.isfinite(fb).all():
            raise ValueError(f"fallback_slots must be 6 finite values, got {fb.shape}")
        self._retargeter: Any = hand_retargeter
        self.revo2_upper_limits = tuple(float(x) for x in revo2_upper_limits)
        self.stale_timeout_s = float(stale_timeout_s)
        self._fallback = np.clip(fb, 0.0, 1.0).astype(np.float32)

        self._lock = threading.Lock()
        self._idle_cond = threading.Condition(self._lock)
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._warmup_done = threading.Event()
        self._thread: threading.Thread | None = None

        self._pending_input: tuple[HandTeleopFrame, HandTeleopFrame, float | None, int] | None = None
        self._latest_left = self._fallback.copy()
        self._latest_right = self._fallback.copy()
        self._latest_time: float | None = None
        self._latest_seq: int = -1
        self._reset_gen: int = 0
        self._reset_pending: bool = False
        self._warmup_requested: bool = False
        self._warmup_compile_s: float = 0.0
        self._warmup_error: BaseException | None = None
        self._in_flight: bool = False

        self._solve_count: int = 0
        self._drop_count: int = 0
        self._error_count: int = 0
        self._overwritten_count: int = 0
        self._last_error: str | None = None
        self._latencies_ms: deque[float] = deque(maxlen=4096)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="emr-anchor1-revo2", daemon=True)
            self._thread.start()

    def warmup(self, *, timeout_s: float = 120.0) -> float:
        """Run ``hand_retargeter.warmup()`` on the dedicated worker thread and wait until ready."""
        self.start()
        with self._lock:
            self._warmup_done.clear()
            self._warmup_error = None
            self._warmup_requested = True
        self._wake_event.set()
        if not self._warmup_done.wait(timeout=timeout_s):
            raise TimeoutError(f"Anchor1AsyncHandWorker warmup timed out after {timeout_s:.1f} s")
        with self._lock:
            if self._warmup_error is not None:
                raise self._warmup_error
            return float(self._warmup_compile_s)

    def submit(
        self, right_frame: HandTeleopFrame, left_frame: HandTeleopFrame, *, dt: float | None = None
    ) -> None:
        """Non-blocking publish of the newest bimanual hand frame (replaces any unconsumed frame)."""
        if not self.is_running:
            self.start()
        with self._lock:
            if self._pending_input is not None:
                self._overwritten_count += 1
            self._pending_input = (right_frame, left_frame, dt, self._reset_gen)
        self._wake_event.set()

    def latest_snapshot(self, *, now: float | None = None) -> tuple[np.ndarray, np.ndarray, bool, int]:
        """Non-blocking read of ``(left_slots [6], right_slots [6], is_stale, sequence_id)``."""
        stamp = time.monotonic() if now is None else float(now)
        with self._lock:
            stale = self._latest_time is None or (stamp - self._latest_time) > self.stale_timeout_s
            return self._latest_left.copy(), self._latest_right.copy(), bool(stale), int(self._latest_seq)

    def flush(self, *, timeout_s: float = 5.0) -> bool:
        """Wait until pending input, reset, and any in-flight hand solve finish."""
        deadline = time.monotonic() + float(timeout_s)
        with self._idle_cond:
            while (
                self._pending_input is not None
                or self._in_flight
                or self._reset_pending
                or self._warmup_requested
            ):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._idle_cond.wait(timeout=rem)
            return True

    def reset(self, *, wait: bool = True, timeout_s: float = 5.0) -> None:
        """Clear mailbox/output to safe fallback and schedule a synchronized worker reset."""
        running = self.is_running
        with self._lock:
            self._reset_gen += 1
            self._pending_input = None
            self._latest_left = self._fallback.copy()
            self._latest_right = self._fallback.copy()
            self._latest_time = None
            self._latest_seq = -1
            self._solve_count = 0
            self._drop_count = 0
            self._error_count = 0
            self._overwritten_count = 0
            self._last_error = None
            self._latencies_ms.clear()
            self._reset_pending = running
        if running:
            self._wake_event.set()
            if wait:
                self.flush(timeout_s=timeout_s)
        else:
            self._retargeter.reset()

    def close(self, *, timeout_s: float = 2.0) -> None:
        """Stop the background hand worker thread cleanly."""
        self._stop_event.set()
        self._wake_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        self._thread = None

    def latency_stats(self) -> LatencyStats:
        with self._lock:
            samples = list(self._latencies_ms)
            compile_s = float(self._warmup_compile_s)
        return LatencyStats.from_samples_ms(samples, compile_s=compile_s)

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.is_running,
                "solve_count": int(self._solve_count),
                "drop_count": int(self._drop_count),
                "error_count": int(self._error_count),
                "overwritten_count": int(self._overwritten_count),
                "latest_sequence": int(self._latest_seq),
                "last_error": self._last_error,
            }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.05)
            self._wake_event.clear()
            while not self._stop_event.is_set():
                with self._lock:
                    do_warmup = self._warmup_requested
                    do_reset = self._reset_pending
                    item = self._pending_input
                    if do_warmup:
                        self._warmup_requested = False
                        self._in_flight = True
                    elif do_reset:
                        self._reset_pending = False
                        self._in_flight = True
                    elif item is not None:
                        self._pending_input = None
                        self._in_flight = True
                    else:
                        self._idle_cond.notify_all()
                        break

                if do_warmup:
                    try:
                        compile_s = float(self._retargeter.warmup())
                    except BaseException as exc:
                        with self._lock:
                            self._warmup_error = exc
                            self._in_flight = False
                            self._idle_cond.notify_all()
                        self._warmup_done.set()
                    else:
                        with self._lock:
                            self._warmup_compile_s = compile_s
                            self._in_flight = False
                            self._idle_cond.notify_all()
                        self._warmup_done.set()
                    continue

                if do_reset:
                    try:
                        self._retargeter.reset()
                    except Exception as exc:
                        with self._lock:
                            self._error_count += 1
                            self._last_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        with self._lock:
                            self._in_flight = False
                            self._idle_cond.notify_all()
                    continue

                assert item is not None
                right_frame, left_frame, dt, gen = item
                t0 = time.perf_counter()
                try:
                    dex_res = self._retargeter.step_bimanual(right_frame, left_frame, dt=dt)
                    assert dex_res.left_joint_pos is not None
                    rh_slots = revo2_joints_to_anchor1_slots(
                        dex_res.joint_pos, upper_limits=self.revo2_upper_limits
                    )
                    lh_slots = revo2_joints_to_anchor1_slots(
                        dex_res.left_joint_pos, upper_limits=self.revo2_upper_limits
                    )
                    solve_ms = (time.perf_counter() - t0) * 1000.0
                    now = time.monotonic()
                    with self._lock:
                        if gen == self._reset_gen:
                            self._latest_left = lh_slots
                            self._latest_right = rh_slots
                            self._latest_time = now
                            self._latest_seq += 1
                            self._solve_count += 1
                            self._latencies_ms.append(solve_ms)
                        self._in_flight = False
                        self._idle_cond.notify_all()
                except ValueError as exc:
                    with self._lock:
                        if gen == self._reset_gen:
                            self._drop_count += 1
                            self._last_error = f"ValueError: {exc}"
                        self._in_flight = False
                        self._idle_cond.notify_all()
                except Exception as exc:
                    with self._lock:
                        if gen == self._reset_gen:
                            self._error_count += 1
                            self._last_error = f"{type(exc).__name__}: {exc}"
                        self._in_flight = False
                        self._idle_cond.notify_all()

        with self._lock:
            self._in_flight = False
            self._idle_cond.notify_all()


class Anchor1WholeBodyTeleop:
    """Unified 50 Hz Anchor 1 streamer: zero-IK body ``H'_5`` + EMR bimanual Revo2 hands.

    Supports both execution modes:
    - **Single-thread (``async_hands=False``, default)**: strict frame-locked synchronous execution
      of bimanual Revo2 retargeting and body ``H'_5`` packing in one thread.
    - **Dual-thread (``async_hands=True``, recommended for hardware stability)**: body ``H'_5``
      runs pure-NumPy on the caller thread without ever waiting on JAX, while bimanual Revo2 runs
      on a dedicated :class:`Anchor1AsyncHandWorker` thread with a 1-slot latest-frame mailbox and
      automatic hold-last-pose fault isolation on dropped/collapsed hand tracker frames.
    """

    def __init__(
        self,
        body: Anchor1SparseTeleop,
        *,
        hand_retargeter: DexterousTeleopRetargeter | None = None,
        enable_hands: bool = True,
        async_hands: bool = False,
        hand_stale_timeout_s: float = 0.25,
        hand_fallback_slots: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        hold_on_hand_error: bool = False,
        revo2_upper_limits: Sequence[float] = ANCHOR1_REVO2_UPPER_LIMITS,
        hand_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.body = body
        self.async_hands = bool(async_hands)
        self.hold_on_hand_error = bool(hold_on_hand_error)
        self.revo2_upper_limits = tuple(float(x) for x in revo2_upper_limits)
        fb = np.asarray(hand_fallback_slots, dtype=np.float32)
        if fb.shape != (6,) or not np.isfinite(fb).all():
            raise ValueError(f"hand_fallback_slots must be 6 finite values, got {fb.shape}")
        self._fallback_slots = np.clip(fb, 0.0, 1.0).astype(np.float32)
        self._last_sync_left = self._fallback_slots.copy()
        self._last_sync_right = self._fallback_slots.copy()
        self._sync_hand_seq = -1
        self._sync_hand_drops = 0
        self._hand_retargeter: Any = hand_retargeter
        if hand_retargeter is None and enable_hands:
            from emr.tasks.teleop.config import ANCHOR1_REVO2_TELEOP_PRESET
            from emr.tasks.teleop.dexterous import DexterousTeleopRetargeter

            cfg_kw = {**ANCHOR1_REVO2_TELEOP_PRESET, **(hand_overrides or {})}
            cfg_kw.setdefault("fps", body.fps)
            self._hand_retargeter = DexterousTeleopRetargeter("brainco_revo2", **cfg_kw)
        self._hand_worker: Anchor1AsyncHandWorker | None = (
            Anchor1AsyncHandWorker(
                self._hand_retargeter,
                revo2_upper_limits=self.revo2_upper_limits,
                stale_timeout_s=hand_stale_timeout_s,
                fallback_slots=self._fallback_slots,
            )
            if (self.async_hands and self._hand_retargeter is not None)
            else None
        )
        self._latencies_ms: deque[float] = deque(maxlen=4096)

    @property
    def hand_retargeter(self) -> Any:
        return self._hand_retargeter

    @property
    def hand_worker(self) -> Anchor1AsyncHandWorker | None:
        return self._hand_worker

    def start(self) -> None:
        """Start the background hand worker thread (no-op in single-thread mode)."""
        if self._hand_worker is not None:
            self._hand_worker.start()

    def close(self, *, timeout_s: float = 2.0) -> None:
        """Stop the background hand worker thread cleanly (no-op in single-thread mode)."""
        if self._hand_worker is not None:
            self._hand_worker.close(timeout_s=timeout_s)

    def __enter__(self) -> Anchor1WholeBodyTeleop:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def warmup(self) -> float:
        if self._hand_worker is not None:
            return float(self._hand_worker.warmup())
        if self._hand_retargeter is None:
            return 0.0
        return float(self._hand_retargeter.warmup())

    def flush_hands(self, *, timeout_s: float = 5.0) -> bool:
        """Wait for any pending/in-flight async hand solve (always True in single-thread mode)."""
        if self._hand_worker is None:
            return True
        return self._hand_worker.flush(timeout_s=timeout_s)

    def reset(self) -> None:
        self.body.reset()
        self._latencies_ms.clear()
        self._last_sync_left = self._fallback_slots.copy()
        self._last_sync_right = self._fallback_slots.copy()
        self._sync_hand_seq = -1
        self._sync_hand_drops = 0
        if self._hand_worker is not None:
            self._hand_worker.reset(wait=True)
        elif self._hand_retargeter is not None:
            self._hand_retargeter.reset()

    def step(
        self,
        body_frame: FullBodyFrame | Anchor5Frame,
        *,
        right_hand: HandTeleopFrame | None = None,
        left_hand: HandTeleopFrame | None = None,
        dt: float | None = None,
        source_sequence: int | None = None,
        sample_time: float | None = None,
        pack_packet: bool = True,
    ) -> Anchor1StepResult:
        """Process body ``H'_5`` + optional bimanual Revo2 hands (sync or async) into Protocol-v5."""
        t0 = time.perf_counter()
        lh_slots: np.ndarray | None = None
        rh_slots: np.ndarray | None = None
        hand_stale = False
        hand_seq = -1

        if right_hand is not None or left_hand is not None:
            if right_hand is None or left_hand is None:
                raise ValueError("Anchor 1 Revo2 side-channel requires both right_hand and left_hand frames together")
            if self._hand_retargeter is None:
                raise RuntimeError("Hand frames supplied but hand_retargeter is disabled")
            if self._hand_worker is not None:
                self._hand_worker.submit(right_hand, left_hand, dt=dt)
                lh_slots, rh_slots, hand_stale, hand_seq = self._hand_worker.latest_snapshot()
            else:
                try:
                    dex_res = self._hand_retargeter.step_bimanual(right_hand, left_hand, dt=dt)
                    assert dex_res.left_joint_pos is not None
                    rh_slots = revo2_joints_to_anchor1_slots(
                        dex_res.joint_pos, upper_limits=self.revo2_upper_limits
                    )
                    lh_slots = revo2_joints_to_anchor1_slots(
                        dex_res.left_joint_pos, upper_limits=self.revo2_upper_limits
                    )
                    self._last_sync_left = lh_slots
                    self._last_sync_right = rh_slots
                    self._sync_hand_seq += 1
                    hand_seq = self._sync_hand_seq
                except ValueError:
                    if not self.hold_on_hand_error:
                        raise
                    self._sync_hand_drops += 1
                    lh_slots = self._last_sync_left.copy()
                    rh_slots = self._last_sync_right.copy()
                    hand_stale = True
                    hand_seq = self._sync_hand_seq
        elif self._hand_worker is not None:
            lh_slots, rh_slots, hand_stale, hand_seq = self._hand_worker.latest_snapshot()

        res = self.body.step(
            body_frame,
            dt=dt,
            source_sequence=source_sequence,
            sample_time=sample_time,
            left_hand_revo2=lh_slots,
            right_hand_revo2=rh_slots,
            pack_packet=pack_packet,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(total_ms)
        res.latency_ms = total_ms
        res.hand_stale = hand_stale
        res.hand_sequence = hand_seq
        return res

    def latency_stats(self) -> LatencyStats:
        if self._hand_worker is not None:
            compile_s = self._hand_worker.latency_stats().compile_s
        elif self._hand_retargeter is not None:
            compile_s = self._hand_retargeter.latency_stats().compile_s
        else:
            compile_s = 0.0
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=compile_s)

    def hand_latency_stats(self) -> LatencyStats:
        """Per-step latency stats of the bimanual Revo2 hand solver (worker thread when async)."""
        if self._hand_worker is not None:
            return self._hand_worker.latency_stats()
        if self._hand_retargeter is not None:
            return self._hand_retargeter.latency_stats()
        return LatencyStats.from_samples_ms([])

    def hand_diagnostics(self) -> dict[str, Any]:
        """Health counters for the Revo2 hand channel (solves, dropped tracker frames, overwrites)."""
        if self._hand_worker is not None:
            return {"mode": "async", **self._hand_worker.diagnostics()}
        return {
            "mode": "sync",
            "running": False,
            "solve_count": int(self._sync_hand_seq + 1),
            "drop_count": int(self._sync_hand_drops),
            "error_count": 0,
            "overwritten_count": 0,
            "latest_sequence": int(self._sync_hand_seq),
            "last_error": None,
        }
