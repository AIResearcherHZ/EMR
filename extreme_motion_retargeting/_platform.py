"""Operating-system specifics of EMR in one place: Linux, macOS (Apple Silicon) and Windows (x86_64).

Linux keeps its behaviour exactly (core pinning, ``taskset`` / ``systemd-run`` wrappers, ``flock``,
``ru_maxrss`` in KiB); the other systems get the nearest equivalent or a no-op. Nothing here imports
torch or JAX at import time.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

LinkMode = Literal["symlink", "junction", "copy", "kept"]

_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003


def pin_process_to_cores(cores: Sequence[int]) -> bool:
    """Pin this process (and the threads it starts later) to ``cores``; False where the OS has no
    affinity call (macOS, Windows), which leaves scheduling to the OS."""
    if not hasattr(os, "sched_setaffinity"):
        return False
    os.sched_setaffinity(0, cores)
    return True


def pinned_command(cmd: Sequence[str], core: int | None = None, memory_max: str | None = None) -> list[str]:
    """``cmd`` run on ``core`` and under a ``memory_max`` cap (e.g. ``"8G"``) on Linux (``taskset`` inside a
    ``systemd-run --user --scope``); elsewhere ``cmd`` as given, unpinned.

    Raises:
        NotImplementedError: ``memory_max`` off Linux, where no cap can be set.
    """
    if sys.platform != "linux":
        if memory_max:
            raise NotImplementedError("a memory cap needs systemd-run (Linux)")
        return list(cmd)
    out = list(cmd)
    if core is not None:
        out = ["taskset", "-c", str(core), *out]
    if memory_max:
        out = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={memory_max}", *out]
    return out


def peak_rss_gb() -> float | None:
    """Peak resident memory of this process so far, in the unit Linux runs have always stored
    (``ru_maxrss`` KiB / 1e6); None when Windows does not report it."""
    if sys.platform == "win32":
        peak = _windows_peak_working_set()
        return None if peak is None else peak / 1024 / 1e6
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 / 1e6 if sys.platform == "darwin" else peak / 1e6


def _windows_peak_working_set() -> int | None:
    """``PeakWorkingSetSize`` (bytes) of ``GetProcessMemoryInfo`` for this process."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                         "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
        ]

    get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    counters = Counters(cb=ctypes.sizeof(Counters))
    if not get_info(wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[bool]:
    """Hold an exclusive lock on the file ``path`` (created if missing) for the block, waiting for other
    processes that hold it: ``flock`` on POSIX, ``msvcrt.locking`` on Windows. Yields whether the lock is
    held; where the file cannot be opened or the file system cannot lock, the block runs unlocked."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd: int | None = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        fd = None
    locked = fd is not None and _lock(fd)
    try:
        yield locked
    finally:
        if fd is not None:
            if locked:
                _unlock(fd)
            os.close(fd)


def _lock(fd: int) -> bool:
    """Wait for an exclusive lock on ``fd``; False when the file system cannot lock."""
    try:
        if sys.platform == "win32":
            _wait_msvcrt_lock(fd)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        return False
    return True


def _wait_msvcrt_lock(fd: int) -> None:
    """``LK_LOCK`` gives up after ten one-second tries (``EDEADLK``); a cache build can take longer."""
    import msvcrt

    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            return
        except OSError as exc:
            if exc.errno != errno.EDEADLK:
                raise


def _unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def link_or_copy(target: Path, dst: Path, *, force: bool = False) -> LinkMode:
    """Make ``dst`` point at ``target``: a relative symlink, or on Windows without the symlink privilege
    a directory junction (a copy when that fails too) or a file copy. An existing ``dst`` is kept unless
    ``force``. Returns how ``dst`` was made."""
    if os.path.lexists(dst):
        if not force:
            return "kept"
        remove_entry(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    is_dir = target.is_dir()
    try:
        dst.symlink_to(_relative_target(target, dst), target_is_directory=is_dir)
        return "symlink"
    except OSError:
        if sys.platform != "win32":
            raise
    if is_dir:
        try:
            _make_junction(target, dst)
            return "junction"
        except (OSError, subprocess.CalledProcessError):
            _copy_tree(target, dst)
    else:
        shutil.copy2(target, dst)
    return "copy"


def _relative_target(target: Path, dst: Path) -> str:
    """``target`` relative to ``dst``'s folder: as spelled when that reaches ``target`` from the folder's real
    location (where the OS resolves a relative link), else from that real location; absolute across
    Windows drives."""
    target_abs = os.path.abspath(target)
    try:
        spelled = os.path.relpath(target_abs, os.path.abspath(dst.parent))
        if os.path.realpath(os.path.join(dst.parent, spelled)) == os.path.realpath(target_abs):
            return spelled
        return os.path.relpath(target_abs, os.path.realpath(dst.parent))
    except ValueError:
        return target_abs


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy a folder skipping cyclic or broken symlinks (e.g. ``agibot_x2``'s ``meshes/meshes -> .``)
    without creating symlinks on Windows."""
    def ignore(directory: str, names: list[str]) -> set[str]:
        dir_real = os.path.realpath(directory)
        skip: set[str] = set()
        for name in names:
            entry = os.path.join(directory, name)
            if not os.path.islink(entry):
                continue
            if not os.path.exists(entry):
                skip.add(name)
                continue
            target_real = os.path.realpath(entry)
            try:
                if os.path.commonpath([target_real, dir_real]) == target_real:
                    skip.add(name)
            except ValueError:
                pass
        return skip

    shutil.copytree(src, dst, ignore=ignore)


def _make_junction(target: Path, dst: Path) -> None:
    """Windows directory junction ``dst -> target`` (no privilege needed; local volumes only).
    ``mklink`` stores the target absolute, as every junction does."""
    subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), os.path.abspath(target)], check=True, capture_output=True)


def remove_entry(path: Path) -> None:
    """Remove ``path`` if it exists: unlinks symlinks, files and Windows junctions, and deletes directories."""
    if not os.path.lexists(path):
        return
    if path.is_symlink() or path.is_file() or _is_junction(path):
        os.unlink(path)
    else:
        shutil.rmtree(path)


def _is_junction(path: Path) -> bool:
    return getattr(os.lstat(path), "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT


def ffmpeg_concat_entry(path: Path, base: Path) -> str:
    """``file '<path>'`` line of an ffmpeg concat list kept in ``base``: ``path`` relative to ``base`` with
    forward slashes (which ffmpeg reads on every OS), single quotes escaped as ``'\\''``."""
    rel = Path(os.path.relpath(path, base)).as_posix()
    return "file '" + rel.replace("'", "'\\''") + "'"


def default_torch_device() -> str:
    """``"cuda"`` when torch sees a CUDA GPU, else ``"cpu"``. Apple's MPS is never chosen: EMR computes in
    float64, which MPS lacks, and keeps results equal to the CPU's up to rounding."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


__all__ = [
    "LinkMode",
    "default_torch_device",
    "ffmpeg_concat_entry",
    "file_lock",
    "link_or_copy",
    "peak_rss_gb",
    "pin_process_to_cores",
    "pinned_command",
    "remove_entry",
]
