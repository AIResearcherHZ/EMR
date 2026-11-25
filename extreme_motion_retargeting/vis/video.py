"""Video writers for rendered frames: MP4 through ``imageio_ffmpeg``, GIF through PIL.

``imageio_ffmpeg`` (which ships its own ffmpeg binary) is an optional dependency, installed
with ``uv sync --extra vis``; it is imported lazily so the rest of the package works
without it. :func:`write_gif` needs only PIL.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

_MISSING_FFMPEG = (
    "write_mp4 needs the optional dependency 'imageio-ffmpeg'; install it with "
    "`uv sync --extra vis` (or use write_gif, which only needs PIL)."
)


def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    """``[H, W, 3]`` uint8 view of a frame (gray, RGBA and float ``[0, 1]`` input accepted)."""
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
    """Pad ``[H, W, C]`` by one replicated row / column where ``H`` or ``W`` is odd.

    ``yuv420p`` (the pixel format most players accept) needs even dimensions.
    """
    pad_h, pad_w = frame.shape[0] % 2, frame.shape[1] % 2
    if pad_h or pad_w:
        frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return frame


def _frames(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Validate frames lazily: uint8 RGB, all with the size of the first one."""
    size: tuple[int, int] | None = None
    for k, frame in enumerate(frames):
        frame = _as_rgb_uint8(frame)
        if size is None:
            size = frame.shape[:2]
        elif frame.shape[:2] != size:
            raise ValueError(f"frame {k} has size {frame.shape[:2]}, expected {size}")
        yield frame


def write_mp4(
    path: str | Path,
    frames: Iterable[np.ndarray],
    fps: float = 30.0,
    quality: float = 8.0,
) -> Path:
    """Encode frames into an H.264 MP4 file (``yuv420p``, playable in browsers).

    Frames are consumed lazily, so a generator of rendered frames never has to be held in
    memory. Odd frame dimensions are padded to even ones (see :func:`pad_to_even`).

    Args:
        path: output file; parent directories are created.
        frames: iterable of ``[H, W, 3|4]`` images (uint8, or float in ``[0, 1]``), all of
            the same size.
        fps: frames per second.
        quality: ``imageio_ffmpeg`` quality from 0 (worst) to 10 (best).

    Returns:
        The output path.

    Raises:
        ImportError: if ``imageio_ffmpeg`` is not installed.
        ValueError: if there are no frames or their sizes differ.
    """
    try:
        import imageio_ffmpeg
    except ImportError as err:
        raise ImportError(_MISSING_FFMPEG) from err

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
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
                    macro_block_size=2,  # sizes are already even: never rescale
                )
                writer.send(None)  # start the ffmpeg process
            writer.send(np.ascontiguousarray(frame))
            count += 1
    finally:
        if writer is not None:
            writer.close()
    if count == 0:
        raise ValueError("no frames to write")
    return path


def write_gif(
    path: str | Path,
    frames: Iterable[np.ndarray],
    fps: float = 15.0,
    loop: int = 0,
) -> Path:
    """Write frames as an animated GIF with PIL (fallback when ffmpeg is unavailable).

    All frames are held in memory and quantized to 256 colours; prefer :func:`write_mp4`
    for long or large videos.

    Args:
        path: output file; parent directories are created.
        frames: iterable of ``[H, W, 3|4]`` images (uint8, or float in ``[0, 1]``).
        fps: frames per second (GIF delays are stored in 10 ms units).
        loop: number of loops (0 = forever).

    Returns:
        The output path.
    """
    from PIL import Image

    images = [Image.fromarray(f) for f in _frames(frames)]
    if not images:
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(10, int(round(1000.0 / fps))),
        loop=loop,
    )
    return path
