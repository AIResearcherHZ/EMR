"""ZMQ Protocol-v5 wire format, timing metadata, causal window, publisher, and subscriber for Anchor 1.

Lazily imports ``pyzmq`` only when binding or connecting a real ZMQ socket.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import struct
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emr.tasks.teleop.anchor1.common import (
    ANCHOR1_HEADER_SIZE,
    ANCHOR1_PROTOCOL_VERSION,
    ANCHOR1_WINDOW_FRAMES,
    align_quat_hemisphere,
)
from emr.tasks.teleop.types import normalize_quat_wxyz

_DTYPE_TO_WIRE: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "f32",
    np.dtype(np.float64): "f64",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
    np.dtype(np.uint8): "u8",
    np.dtype(np.bool_): "bool",
}
_WIRE_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("?"),
}

_WIRE_HEADER_CACHE: dict[tuple[int, int, tuple[tuple[str, str, tuple[int, ...]], ...]], bytes] = {}


# --------------------------------------------------------------------------- timing & causal window


def monotonic_clock_id() -> int:
    """Identify a Linux boot and time namespace via FNV-1a (0 on non-Linux or unavailable)."""
    try:
        domain = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        domain += ":" + os.readlink("/proc/self/ns/time")
    except OSError:
        return 0
    value = 14695981039346656037
    for byte in domain.encode("utf-8"):
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value & ((1 << 63) - 1)


class Anchor1SampleClock:
    """Monotonic v5 sample identity/timestamp tracker matching Anchor 1's ``SparseSampleClock``."""

    def __init__(self) -> None:
        self.process_id: int = uuid.uuid4().int & ((1 << 63) - 1)
        self.clock_id: int = monotonic_clock_id()
        self.session: int = -1
        self.source_sequence: int | None = None
        self.sample_id: int = -1
        self.sample_time: float | None = None
        self.reset()

    def reset(self) -> None:
        self.session += 1
        self.source_sequence = None
        self.sample_id = -1
        self.sample_time = None

    def observe(
        self, source_sequence: int | None = None, sample_time: float | None = None
    ) -> tuple[int, float]:
        stamp = time.monotonic() if sample_time is None else float(sample_time)
        if not math.isfinite(stamp) or stamp < 0.0:
            raise ValueError("sample_time must be finite, nonnegative monotonic seconds")
        if source_sequence is None or source_sequence != self.source_sequence:
            if self.sample_time is not None and stamp <= self.sample_time:
                raise ValueError("new samples must advance monotonic time")
            self.source_sequence = source_sequence
            self.sample_id += 1
            self.sample_time = stamp
        assert self.sample_time is not None
        return self.sample_id, self.sample_time

    def fields(self, sample_ids: Sequence[int], sample_times: Sequence[float]) -> dict[str, np.ndarray]:
        return {
            "sparse_sample_id": np.asarray(sample_ids, dtype=np.int64),
            "sparse_sample_time": np.asarray(sample_times, dtype=np.float64),
            "sparse_session_id": np.asarray([self.process_id, self.session], dtype=np.int64),
            "sparse_clock_id": np.asarray([self.clock_id], dtype=np.int64),
        }


def validate_anchor1_timing(fields: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Validate Anchor 1 v5 timing metadata fields."""
    specs: dict[str, tuple[Any, tuple[int, ...]]] = {
        "sparse_sample_id": (np.int64, (ANCHOR1_WINDOW_FRAMES,)),
        "sparse_sample_time": (np.float64, (ANCHOR1_WINDOW_FRAMES,)),
        "sparse_session_id": (np.int64, (2,)),
        "sparse_clock_id": (np.int64, (1,)),
    }
    if set(fields) != set(specs):
        raise ValueError("V5 timing requires sample IDs, times, session and clock ID together")
    result: dict[str, np.ndarray] = {}
    for key, (dtype, shape) in specs.items():
        value = np.asarray(fields[key], dtype=dtype)
        if value.shape != shape or not np.isfinite(value).all() or bool(np.any(value.astype(np.float64) < 0.0)):
            raise ValueError(f"invalid {key}: expected nonnegative finite {shape}")
        result[key] = np.ascontiguousarray(value)
    ids, stamps = result["sparse_sample_id"], result["sparse_sample_time"]
    di, dt = np.diff(ids), np.diff(stamps)
    if np.any(di < 0) or np.any(dt < 0) or np.any((di == 0) != (dt == 0)):
        raise ValueError("sample IDs and times must advance together; repeats keep both unchanged")
    return result


class Anchor1CausalWindow:
    """Five-frame causal VR-5 (and optional Revo2 hand) window for live Anchor 1 streaming."""

    def __init__(self, *, enforce_hemisphere: bool = True) -> None:
        self.enforce_hemisphere = bool(enforce_hemisphere)
        self.position: deque[np.ndarray] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.quaternion_wxyz: deque[np.ndarray] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.frame_index: deque[int] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.left_hand_revo2: deque[np.ndarray] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.right_hand_revo2: deque[np.ndarray] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.clock = Anchor1SampleClock()
        self.sample_ids: deque[int] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)
        self.sample_times: deque[float] = deque(maxlen=ANCHOR1_WINDOW_FRAMES)

    def append(
        self,
        position_vr5: np.ndarray,
        quaternion_wxyz_vr5: np.ndarray,
        frame_index: int,
        *,
        source_sequence: int | None = None,
        sample_time: float | None = None,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
    ) -> None:
        pos = np.asarray(position_vr5, dtype=np.float32)
        quat = normalize_quat_wxyz(np.asarray(quaternion_wxyz_vr5, dtype=np.float64))
        if pos.shape != (5, 3) or quat.shape != (5, 4):
            raise ValueError(f"Expected VR-5 position [5,3] and quaternion [5,4], got {pos.shape} and {quat.shape}")
        if not np.isfinite(pos).all():
            raise ValueError("VR-5 position contains NaN or Inf")
        if (left_hand_revo2 is None) != (right_hand_revo2 is None):
            raise ValueError("left_hand_revo2 and right_hand_revo2 must be provided together")
        if self.frame_index and frame_index != self.frame_index[-1] + 1:
            raise ValueError(
                f"Live sparse frame index must be consecutive: previous={self.frame_index[-1]}, new={frame_index}"
            )
        if (
            source_sequence is not None
            and self.clock.source_sequence is not None
            and source_sequence < self.clock.source_sequence
        ):
            self.clear()

        if self.enforce_hemisphere and self.quaternion_wxyz:
            quat = align_quat_hemisphere(quat, self.quaternion_wxyz[-1])

        sample_id, stamp = self.clock.observe(source_sequence, sample_time)
        self.sample_ids.append(sample_id)
        self.sample_times.append(stamp)
        self.position.append(pos.copy())
        self.quaternion_wxyz.append(quat.astype(np.float32))
        self.frame_index.append(int(frame_index))
        if left_hand_revo2 is not None and right_hand_revo2 is not None:
            lh = np.asarray(left_hand_revo2, dtype=np.float32)
            rh = np.asarray(right_hand_revo2, dtype=np.float32)
            if lh.shape != (6,) or rh.shape != (6,):
                raise ValueError(f"Revo2 hand vectors must have shape (6,), got {lh.shape} and {rh.shape}")
            if not np.isfinite(lh).all() or not np.isfinite(rh).all():
                raise ValueError("Revo2 hand vectors contain NaN or Inf")
            self.left_hand_revo2.append(np.clip(lh, 0.0, 1.0))
            self.right_hand_revo2.append(np.clip(rh, 0.0, 1.0))
        else:
            self.left_hand_revo2.clear()
            self.right_hand_revo2.clear()

    @property
    def ready(self) -> bool:
        return len(self.frame_index) == ANCHOR1_WINDOW_FRAMES

    @property
    def has_revo2_hands(self) -> bool:
        return (
            len(self.left_hand_revo2) == ANCHOR1_WINDOW_FRAMES
            and len(self.right_hand_revo2) == ANCHOR1_WINDOW_FRAMES
        )

    def clear(self) -> None:
        self.position.clear()
        self.quaternion_wxyz.clear()
        self.frame_index.clear()
        self.left_hand_revo2.clear()
        self.right_hand_revo2.clear()
        self.sample_ids.clear()
        self.sample_times.clear()
        self.clock.reset()

    def timing(self) -> dict[str, np.ndarray]:
        return self.clock.fields(list(self.sample_ids), list(self.sample_times))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.ready:
            raise RuntimeError(f"Sparse causal window has {len(self.frame_index)}/{ANCHOR1_WINDOW_FRAMES} frames")
        return (
            np.stack(self.position).astype(np.float32, copy=False),
            np.stack(self.quaternion_wxyz).astype(np.float32, copy=False),
            np.asarray(self.frame_index, dtype=np.int64),
        )

    def hand_arrays(self) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        if not self.has_revo2_hands:
            return None, None
        return (
            np.stack(self.left_hand_revo2).astype(np.float32, copy=False),
            np.stack(self.right_hand_revo2).astype(np.float32, copy=False),
        )


# --------------------------------------------------------------------------- ZMQ Protocol-v5 wire format


def _build_wire_header(
    fields: list[dict[str, Any]], *, version: int = ANCHOR1_PROTOCOL_VERSION, count: int = 1
) -> bytes:
    cache_key = (
        int(version),
        int(count),
        tuple((str(f["name"]), str(f["dtype"]), tuple(int(d) for d in f["shape"])) for f in fields),
    )
    cached = _WIRE_HEADER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    header = {"v": int(version), "endian": "le", "count": int(count), "fields": fields}
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(encoded) > ANCHOR1_HEADER_SIZE:
        raise ValueError(f"Protocol header too large: {len(encoded)} > {ANCHOR1_HEADER_SIZE}")
    padded = encoded.ljust(ANCHOR1_HEADER_SIZE, b"\x00")
    if len(_WIRE_HEADER_CACHE) < 64:
        _WIRE_HEADER_CACHE[cache_key] = padded
    return padded


def pack_anchor1_pose_message(
    pose_data: Mapping[str, np.ndarray],
    *,
    topic: str = "pose",
    version: int = ANCHOR1_PROTOCOL_VERSION,
) -> bytes:
    """Pack numpy arrays into Anchor 1's wire format: ``[topic][1280-byte JSON header][LE binary payload]``."""
    fields: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for key, raw_val in pose_data.items():
        if not isinstance(raw_val, np.ndarray):
            continue
        val = raw_val
        dtype_str = _DTYPE_TO_WIRE.get(val.dtype)
        if dtype_str is None:
            dtype_str = "f32"
            val = val.astype(np.float32)
        if not val.flags["C_CONTIGUOUS"]:
            val = np.ascontiguousarray(val)
        if val.dtype.byteorder == ">":
            val = val.astype(val.dtype.newbyteorder("<"))
        fields.append({"name": key, "dtype": dtype_str, "shape": list(val.shape)})
        chunks.append(val.tobytes())
    header = _build_wire_header(fields, version=version, count=1)
    return topic.encode("utf-8") + header + b"".join(chunks)


def unpack_anchor1_pose_message(
    packet: bytes, *, topic: str = "pose"
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unpack an Anchor 1 wire packet back into ``(header_dict, field_arrays)``."""
    topic_bytes = topic.encode("utf-8")
    if not packet.startswith(topic_bytes):
        raise ValueError(f"Packet does not start with topic {topic!r}")
    offset = len(topic_bytes)
    if len(packet) < offset + ANCHOR1_HEADER_SIZE:
        raise ValueError("Packet truncated before end of 1280-byte header")
    raw_header = packet[offset : offset + ANCHOR1_HEADER_SIZE].rstrip(b"\x00")
    header = json.loads(raw_header.decode("utf-8"))
    cursor = offset + ANCHOR1_HEADER_SIZE
    out: dict[str, np.ndarray] = {}
    for entry in header["fields"]:
        dtype = _WIRE_TO_DTYPE[entry["dtype"]]
        shape = tuple(int(d) for d in entry["shape"])
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if cursor + nbytes > len(packet):
            raise ValueError(f"Packet truncated while reading field {entry['name']!r}")
        arr = np.frombuffer(packet, dtype=dtype, count=int(np.prod(shape, dtype=np.int64)), offset=cursor).reshape(
            shape
        )
        out[entry["name"]] = arr.copy()
        cursor += nbytes
    if cursor != len(packet):
        raise ValueError(f"Unexpected trailing bytes in packet: {len(packet) - cursor}")
    return header, out


def pack_anchor1_v5_window(
    position_window: np.ndarray,
    quaternion_wxyz_window: np.ndarray,
    frame_indices: np.ndarray,
    *,
    topic: str = "pose",
    timing: Mapping[str, Any] | None = None,
    left_trigger: float | None = None,
    right_trigger: float | None = None,
    left_hand_revo2: np.ndarray | None = None,
    right_hand_revo2: np.ndarray | None = None,
) -> bytes:
    """Validate and pack one Anchor 1 Sparse Human Protocol-v5 ZMQ window.

    Byte-for-byte compatible with ``ArchonRobotics/anchor``'s ``pack_sparse_v5_window``.
    """
    position = np.asarray(position_window, dtype=np.float32)
    quaternion = np.asarray(quaternion_wxyz_window, dtype=np.float32)
    indices = np.asarray(frame_indices, dtype=np.int64)
    if position.shape != (ANCHOR1_WINDOW_FRAMES, 5, 3):
        raise ValueError(
            f"Sparse position window must have shape {(ANCHOR1_WINDOW_FRAMES, 5, 3)}, got {position.shape}"
        )
    if quaternion.shape != (ANCHOR1_WINDOW_FRAMES, 5, 4):
        raise ValueError(
            f"Sparse quaternion window must have shape {(ANCHOR1_WINDOW_FRAMES, 5, 4)}, got {quaternion.shape}"
        )
    if indices.shape != (ANCHOR1_WINDOW_FRAMES,):
        raise ValueError(f"Sparse frame indices must have shape {(ANCHOR1_WINDOW_FRAMES,)}, got {indices.shape}")
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Sparse v5 window contains NaN or Inf")
    q_norm = np.linalg.norm(quaternion, axis=-1)
    if np.any(q_norm < 1e-6):
        raise ValueError("Sparse v5 window contains a zero quaternion")
    quaternion = quaternion / q_norm[..., None]
    if np.any(np.diff(indices) != 1):
        raise ValueError(f"Sparse frame indices must be consecutive, got {indices.tolist()}")

    if (left_trigger is None) != (right_trigger is None):
        raise ValueError("left_trigger and right_trigger must be provided together")
    if (left_hand_revo2 is None) != (right_hand_revo2 is None):
        raise ValueError("left_hand_revo2 and right_hand_revo2 must be provided together")

    message: dict[str, np.ndarray] = {
        "sparse_position": np.ascontiguousarray(position, dtype=np.float32),
        "sparse_orientation": np.ascontiguousarray(quaternion, dtype=np.float32),
        "frame_index": np.ascontiguousarray(indices, dtype=np.int64),
    }
    if timing is not None:
        message.update(validate_anchor1_timing(timing))
    if left_trigger is not None and right_trigger is not None:
        triggers = np.asarray([left_trigger, right_trigger], dtype=np.float32)
        if not np.isfinite(triggers).all() or np.any((triggers < 0.0) | (triggers > 1.0)):
            raise ValueError(f"Revo2 triggers must be finite and in [0, 1], got {triggers.tolist()}")
        message["left_trigger"] = np.ascontiguousarray(triggers[:1])
        message["right_trigger"] = np.ascontiguousarray(triggers[1:])
    if left_hand_revo2 is not None and right_hand_revo2 is not None:
        left_h = np.asarray(left_hand_revo2, dtype=np.float32)
        right_h = np.asarray(right_hand_revo2, dtype=np.float32)
        exp_hand = (ANCHOR1_WINDOW_FRAMES, 6)
        if left_h.shape != exp_hand or right_h.shape != exp_hand:
            raise ValueError(f"Revo2 hand windows must have shape {exp_hand}, got {left_h.shape} and {right_h.shape}")
        if (
            not np.isfinite(left_h).all()
            or not np.isfinite(right_h).all()
            or np.any((left_h < 0.0) | (left_h > 1.0))
            or np.any((right_h < 0.0) | (right_h > 1.0))
        ):
            raise ValueError("Revo2 full-hand values must be finite and in [0, 1]")
        message["left_hand_revo2"] = np.ascontiguousarray(left_h)
        message["right_hand_revo2"] = np.ascontiguousarray(right_h)

    return pack_anchor1_pose_message(message, topic=topic, version=ANCHOR1_PROTOCOL_VERSION)


def unpack_anchor1_v5_window(packet: bytes, *, topic: str = "pose") -> dict[str, Any]:
    """Unpack and validate a Protocol-v5 sparse window packet."""
    header, fields = unpack_anchor1_pose_message(packet, topic=topic)
    if int(header.get("v", -1)) != ANCHOR1_PROTOCOL_VERSION:
        raise ValueError(f"Expected protocol version {ANCHOR1_PROTOCOL_VERSION}, got {header.get('v')!r}")
    for required in ("sparse_position", "sparse_orientation", "frame_index"):
        if required not in fields:
            raise ValueError(f"Missing required v5 field {required!r}")
    return {"header": header, **fields}


def build_anchor1_command_message(
    *,
    start: bool = False,
    stop: bool = False,
    planner: bool = False,
    pause: bool = False,
    delta_heading: float | None = None,
) -> bytes:
    """Assemble an Anchor 1 ``command`` topic wire message."""
    fields: list[dict[str, Any]] = [
        {"name": "start", "dtype": "u8", "shape": [1]},
        {"name": "stop", "dtype": "u8", "shape": [1]},
        {"name": "planner", "dtype": "u8", "shape": [1]},
        {"name": "pause", "dtype": "u8", "shape": [1]},
    ]
    payload = struct.pack("BBBB", int(bool(start)), int(bool(stop)), int(bool(planner)), int(bool(pause)))
    if delta_heading is not None:
        fields.append({"name": "delta_heading", "dtype": "f32", "shape": [1]})
        payload += struct.pack("<f", float(delta_heading))
    return b"command" + _build_wire_header(fields, version=1, count=1) + payload


class Anchor1ZMQPublisher:
    """Optional ZMQ PUB publisher for Anchor 1 Protocol-v5 windows.

    Pass a custom ``socket`` (any object with ``.send(bytes)``) for in-process testing or custom
    transports without installing ``pyzmq``. When ``socket is None``, ``zmq`` is imported lazily.
    """

    def __init__(
        self,
        *,
        port: int = 5556,
        topic: str = "pose",
        settle_seconds: float = 0.0,
        socket: Any = None,
        bind_ip: str = "*",
    ) -> None:
        self.topic = topic
        self.context: Any = None
        self.socket: Any = socket
        if socket is None:
            try:
                zmq: Any = importlib.import_module("zmq")
            except ImportError as exc:
                raise ImportError(
                    "pyzmq is required to bind a live Anchor 1 ZMQ PUB socket "
                    "(install with `uv sync --extra sim-deploy`), or pass a custom socket with .send(bytes)."
                ) from exc
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.PUB)
            self.socket.bind(f"tcp://{bind_ip}:{port}")
        if settle_seconds > 0.0:
            time.sleep(float(settle_seconds))

    def send_packet(self, packet: bytes) -> None:
        self.socket.send(packet)

    def send(
        self,
        position_window: np.ndarray,
        quaternion_wxyz_window: np.ndarray,
        frame_indices: np.ndarray,
        *,
        timing: Mapping[str, Any] | None = None,
        left_trigger: float | None = None,
        right_trigger: float | None = None,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
    ) -> bytes:
        packet = pack_anchor1_v5_window(
            position_window,
            quaternion_wxyz_window,
            frame_indices,
            topic=self.topic,
            timing=timing,
            left_trigger=left_trigger,
            right_trigger=right_trigger,
            left_hand_revo2=left_hand_revo2,
            right_hand_revo2=right_hand_revo2,
        )
        self.socket.send(packet)
        return packet

    def close(self) -> None:
        if self.context is not None:
            self.socket.close(linger=0)
            self.context.term()
            self.context = None


class Anchor1ZMQSubscriber:
    """Non-blocking ZMQ SUB receiver for Anchor 1 Protocol-v5 windows (body ``H'_5`` + optional Revo2).

    Drains queued packets on each :meth:`recv_latest` call so real-time simulation or calibration
    always operates on the freshest 50 Hz packet with zero backlog lag. Pass a custom ``socket``
    (supporting ``recv(flags)`` / raising ``BlockingIOError`` when empty) for in-process testing
    without installing ``pyzmq``.
    """

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5556",
        *,
        topic: str = "pose",
        conflate: bool = True,
        socket: Any = None,
    ) -> None:
        self.endpoint = endpoint
        self.topic = topic
        self.context: Any = None
        self.socket: Any = socket
        self._zmq_noblock: int = 0
        self._zmq_again: type[BaseException] = BlockingIOError
        if socket is None:
            try:
                zmq: Any = importlib.import_module("zmq")
            except ImportError as exc:
                raise ImportError(
                    "pyzmq is required to connect an Anchor 1 ZMQ SUB socket "
                    "(install with `uv sync --extra sim-deploy`), or pass a custom socket."
                ) from exc
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.SUB)
            if conflate:
                self.socket.setsockopt(zmq.CONFLATE, 1)
            self.socket.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))
            self.socket.connect(endpoint)
            self._zmq_noblock = int(zmq.NOBLOCK)
            self._zmq_again = zmq.Again

        self.packet_count: int = 0
        self.dropped_stale_count: int = 0
        self.last_rx_time: float | None = None
        self.last_packet: dict[str, Any] | None = None

    def recv_latest(self, *, now: float | None = None) -> dict[str, Any] | None:
        """Drain all currently queued packets and return the newest unpacked Protocol-v5 message, or ``None``."""
        raw_latest: bytes | None = None
        drained = 0
        while True:
            try:
                pkt = self.socket.recv(flags=self._zmq_noblock) if self.context is not None else self.socket.recv()
            except (self._zmq_again, BlockingIOError):
                break
            if pkt is None:
                break
            raw_latest = pkt
            drained += 1
            if self.context is None:
                # For simple custom sockets that return one packet at a time without NOBLOCK semantics,
                # keep draining until empty/None/BlockingIOError.
                continue

        if raw_latest is None:
            return None

        unpacked = unpack_anchor1_v5_window(raw_latest, topic=self.topic)
        self.packet_count += drained
        if drained > 1:
            self.dropped_stale_count += drained - 1
        self.last_rx_time = time.monotonic() if now is None else float(now)
        self.last_packet = unpacked
        return unpacked

    def age_s(self, *, now: float | None = None) -> float:
        """Seconds elapsed since the last received packet (``inf`` if none received yet)."""
        if self.last_rx_time is None:
            return float("inf")
        stamp = time.monotonic() if now is None else float(now)
        return max(0.0, stamp - self.last_rx_time)

    def close(self) -> None:
        if self.context is not None:
            self.socket.close(linger=0)
            self.context.term()
            self.context = None

    def __enter__(self) -> Anchor1ZMQSubscriber:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
