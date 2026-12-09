"""Video writers for rendered frames: MP4 through ``imageio_ffmpeg``, GIF through PIL."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

_MISSING_FFMPEG = (
    "write_mp4 needs the optional dependency 'imageio-ffmpeg'; install it with `uv sync --extra vis` (or use "
    "write_gif, which only needs PIL)."
)


def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError(f"frames must be [H, W, 3|4] images, got shape {frame.shape}")
    frame = frame[..., :3]
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame, 0.0, 1.0) * 255.0 + 0.5
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def pad_to_even(frame: np.ndarray) -> np.ndarray:
    """Pad ``[H, W, C]`` by one replicated row / column where ``H`` or ``W`` is odd."""
    pad_h, pad_w = frame.shape[0] % 2, frame.shape[1] % 2
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else frame


def _frames(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    size: tuple[int, int] | None = None
    for k, frame in enumerate(frames):
        frame = _as_rgb_uint8(frame)
        if size is None:
            size = frame.shape[:2]
        elif frame.shape[:2] != size:
            raise ValueError(f"frame {k} has size {frame.shape[:2]}, expected {size}")
        yield frame


def write_mp4(path: str | Path, frames: Iterable[np.ndarray], fps: float = 30.0, quality: float = 8.0) -> Path:
    """Encode frames into an H.264 MP4 file (``yuv420p``, playable in browsers)."""
    try:
        import imageio_ffmpeg
    except ImportError as err:
        raise ImportError(_MISSING_FFMPEG) from err
    path, writer, count = Path(path), None, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for frame in _frames(frames):
            frame = pad_to_even(frame)
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    str(path),
                    (frame.shape[1], frame.shape[0]),
                    fps=fps,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    quality=quality,
                    macro_block_size=2,
                )
                writer.send(None)
            writer.send(np.ascontiguousarray(frame))
            count += 1
    finally:
        if writer is not None:
            writer.close()
    if count == 0:
        raise ValueError("no frames to write")
    return path


def write_gif(path: str | Path, frames: Iterable[np.ndarray], fps: float = 15.0, loop: int = 0) -> Path:
    """Write frames as an animated GIF with PIL (fallback when ffmpeg is unavailable)."""
    from PIL import Image

    if not (images := [Image.fromarray(f) for f in _frames(frames)]):
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=max(10, int(round(1000.0 / fps))), loop=loop)
    return path
