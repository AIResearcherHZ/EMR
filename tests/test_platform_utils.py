"""extreme_motion_retargeting._platform: each OS branch, with the OS faked through ``sys.platform`` and stand-in
``fcntl`` / ``msvcrt`` / ``resource`` / ``WinDLL``, and on the real OS where the test runs."""

from __future__ import annotations

import ctypes
import errno
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from extreme_motion_retargeting import _platform
from extreme_motion_retargeting._platform import (
    default_torch_device,
    ffmpeg_concat_entry,
    file_lock,
    link_or_copy,
    peak_rss_gb,
    pin_process_to_cores,
    pinned_command,
)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX behaviour")


# --------------------------------------------------------------------------- core pinning


def test_pin_calls_sched_setaffinity(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cores: calls.append((pid, list(cores))), raising=False)
    assert pin_process_to_cores([3]) is True
    assert calls == [(0, [3])]


def test_pin_is_a_noop_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    assert pin_process_to_cores([3]) is False


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="no affinity on this OS")
def test_pin_on_this_machine():
    cores = sorted(os.sched_getaffinity(0))
    assert pin_process_to_cores(cores) is True
    assert os.sched_getaffinity(0) == set(cores)


def test_pinned_command_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    cmd = ["python", "x.py", "--worker"]
    assert pinned_command(cmd) == cmd
    assert pinned_command(cmd, core=3) == ["taskset", "-c", "3", *cmd]
    assert pinned_command(cmd, core=3, memory_max="8G") == [
        "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=8G", "taskset", "-c", "3", *cmd]


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_pinned_command_elsewhere(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    cmd = ("python", "x.py")
    assert pinned_command(cmd, core=3) == list(cmd)
    with pytest.raises(NotImplementedError):
        pinned_command(cmd, core=3, memory_max="8G")


# --------------------------------------------------------------------------- peak memory


def fake_resource(maxrss: int) -> SimpleNamespace:
    return SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: SimpleNamespace(ru_maxrss=maxrss))


@pytest.mark.parametrize(("platform", "maxrss"), [("linux", 2_500_000), ("darwin", 2_500_000 * 1024)])
def test_peak_rss_posix_units(monkeypatch, platform, maxrss):
    """Linux reports KiB, macOS bytes; both come out as the KiB / 1e6 Linux runs have stored."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "resource", fake_resource(maxrss))
    assert peak_rss_gb() == pytest.approx(2.5)


def test_peak_rss_linux_is_the_former_expression(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "resource", fake_resource(1_234_567))
    assert peak_rss_gb() == 1_234_567 / 1e6


def fake_windll(monkeypatch, peak: int, ok: bool = True) -> None:
    class GetProcessMemoryInfo:
        def __call__(self, handle, counters, cb):
            assert cb == ctypes.sizeof(counters._obj)
            counters._obj.PeakWorkingSetSize = peak
            return int(ok)

    dlls = {"psapi": SimpleNamespace(GetProcessMemoryInfo=GetProcessMemoryInfo())}
    monkeypatch.setattr(ctypes, "WinDLL", dlls.__getitem__, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")


def test_peak_rss_windows(monkeypatch):
    fake_windll(monkeypatch, peak=2_500_000 * 1024)
    assert peak_rss_gb() == pytest.approx(2.5)


def test_peak_rss_windows_failure_is_none(monkeypatch):
    fake_windll(monkeypatch, peak=0, ok=False)
    assert peak_rss_gb() is None


def test_peak_rss_on_this_machine():
    peak = peak_rss_gb()
    assert peak is not None and 0.001 < peak < 1e4


# --------------------------------------------------------------------------- file lock


def test_file_lock_creates_the_file_and_holds(tmp_path):
    path = tmp_path / "deep" / "dir" / "x.npz.lock"
    with file_lock(path) as held:
        assert held is True and path.is_file()


@posix_only
def test_file_lock_excludes_another_open(tmp_path):
    import fcntl

    path = tmp_path / "x.lock"
    with file_lock(path):
        with open(path) as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(path) as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_file_lock_runs_unlocked_when_the_file_cannot_open(tmp_path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    ran = False
    with file_lock(tmp_path / "file" / "x.lock") as held:
        ran = True
    assert ran and held is False


def test_file_lock_runs_unlocked_when_locking_fails(monkeypatch, tmp_path):
    def flock(fd, op):
        if op == 2:
            raise OSError(errno.ENOLCK, "No locks available")
        raise AssertionError("unlock without a lock")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_UN=8, flock=flock))
    with file_lock(tmp_path / "x.lock") as held:
        assert held is False


def fake_msvcrt(monkeypatch, failures: list[int]) -> list[int]:
    calls: list[int] = []

    def locking(fd, mode, nbytes):
        assert nbytes == 1 and os.lseek(fd, 0, os.SEEK_CUR) == 0
        calls.append(mode)
        if mode == 1 and failures:
            raise OSError(failures.pop(0), "lock failed")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, locking=locking))
    return calls


def test_file_lock_windows_waits_past_lk_lock_timeouts(monkeypatch, tmp_path):
    calls = fake_msvcrt(monkeypatch, failures=[errno.EDEADLK, errno.EDEADLK])
    with file_lock(tmp_path / "x.lock") as held:
        assert held is True
    assert calls == [1, 1, 1, 0]


def test_file_lock_windows_other_errors_run_unlocked(monkeypatch, tmp_path):
    calls = fake_msvcrt(monkeypatch, failures=[errno.EACCES])
    with file_lock(tmp_path / "x.lock") as held:
        assert held is False
    assert calls == [1]


# --------------------------------------------------------------------------- links


@pytest.fixture
def tree(tmp_path):
    """``src/`` (a folder with a file) and ``src.txt`` to link to, and ``out/`` to link from."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "src.txt").write_text("b", encoding="utf-8")
    return tmp_path


@posix_only
def test_link_is_a_relative_symlink(tree):
    dst = tree / "out" / "deep" / "src"
    assert link_or_copy(tree / "src", dst) == "symlink"
    assert os.readlink(dst) == os.path.join("..", "..", "src")
    assert (dst / "a.txt").read_text(encoding="utf-8") == "a"
    assert link_or_copy(tree / "src.txt", tree / "out" / "src.txt") == "symlink"
    assert os.readlink(tree / "out" / "src.txt") == os.path.join("..", "src.txt")


@posix_only
def test_link_inside_a_linked_root(tmp_path):
    """Through a linked root (a worktree's ``assets`` -> the shared one), a link inside the root names its
    target through the root, so it does not lead back through the worktree; a link to a folder outside
    is made from the real location of its folder."""
    real = tmp_path / "nas" / "group" / "assets"
    (real / "robots" / "x" / "meshes").mkdir(parents=True)
    (real / "robots" / "y").mkdir()
    (tmp_path / "worktree").mkdir()
    (tmp_path / "worktree" / "assets").symlink_to(os.path.join("..", "nas", "group", "assets"))
    root = tmp_path / "worktree" / "assets"
    assert link_or_copy(root / "robots" / "x" / "meshes", root / "robots" / "y" / "meshes") == "symlink"
    assert os.readlink(real / "robots" / "y" / "meshes") == os.path.join("..", "x", "meshes")

    outside = tmp_path / "elsewhere" / "z"
    outside.mkdir(parents=True)
    assert link_or_copy(outside, root / "robots" / "z") == "symlink"
    assert os.readlink(real / "robots" / "z") == os.path.join("..", "..", "..", "..", "elsewhere", "z")
    assert (real / "robots" / "z").resolve() == outside.resolve()


def test_link_keeps_or_replaces(tree):
    dst = tree / "out" / "src"
    dst.mkdir(parents=True)
    (dst / "old.txt").write_text("old", encoding="utf-8")
    assert link_or_copy(tree / "src", dst) == "kept" and (dst / "old.txt").is_file()
    assert link_or_copy(tree / "src", dst, force=True) in ("symlink", "junction", "copy")
    assert (dst / "a.txt").read_text(encoding="utf-8") == "a" and not (dst / "old.txt").exists()
    assert link_or_copy(tree / "src.txt", dst, force=True) in ("symlink", "copy")
    assert dst.read_text(encoding="utf-8") == "b"
    assert link_or_copy(tree / "src", dst, force=True) in ("symlink", "junction", "copy")
    assert (dst / "a.txt").read_text(encoding="utf-8") == "a" and (tree / "src.txt").read_text(encoding="utf-8") == "b"


def no_symlinks(monkeypatch, platform: str = "win32") -> None:
    def refuse(self, target, target_is_directory=False):
        raise OSError(errno.EPERM, "A required privilege is not held by the client")

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "symlink_to", refuse)


def test_link_windows_falls_back_to_a_junction(monkeypatch, tree):
    made = []
    no_symlinks(monkeypatch)
    monkeypatch.setattr(_platform, "_make_junction", lambda target, dst: made.append((target, dst)))
    dst = tree / "out" / "src"
    assert link_or_copy(tree / "src", dst) == "junction"
    assert made == [(tree / "src", dst)]


@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, "mklink"), OSError(errno.EXDEV, "remote")])
def test_link_windows_copies_a_folder_without_a_junction(monkeypatch, tree, error):
    def fail(target, dst):
        raise error

    no_symlinks(monkeypatch)
    monkeypatch.setattr(_platform, "_make_junction", fail)
    dst = tree / "out" / "src"
    assert link_or_copy(tree / "src", dst) == "copy"
    assert not dst.is_symlink() and (dst / "a.txt").read_text(encoding="utf-8") == "a"


def test_link_windows_copies_a_folder_with_self_symlink(monkeypatch, tree):
    (tree / "src" / "meshes").mkdir()
    (tree / "src" / "meshes" / "a.stl").write_text("mesh", encoding="utf-8")
    (tree / "src" / "meshes" / "meshes").symlink_to(".", target_is_directory=True)
    no_symlinks(monkeypatch)
    monkeypatch.setattr(_platform, "_make_junction", lambda target, dst: (_ for _ in ()).throw(OSError("no junction")))
    dst = tree / "out" / "src"
    assert link_or_copy(tree / "src", dst) == "copy"
    assert (dst / "meshes" / "a.stl").read_text(encoding="utf-8") == "mesh"
    assert not (dst / "meshes" / "meshes").exists()


def test_remove_entry_handles_missing_and_junction(monkeypatch, tmp_path):
    missing = tmp_path / "does_not_exist"
    _platform.remove_entry(missing)
    junc = tmp_path / "junc"
    junc.mkdir()
    unlinked: list[Path] = []
    monkeypatch.setattr(_platform, "_is_junction", lambda p: p == junc)
    monkeypatch.setattr(_platform.os, "unlink", lambda p: unlinked.append(Path(p)))
    _platform.remove_entry(junc)
    assert unlinked == [junc]


def test_link_windows_copies_a_file(monkeypatch, tree):
    no_symlinks(monkeypatch)
    dst = tree / "out" / "src.txt"
    assert link_or_copy(tree / "src.txt", dst) == "copy"
    assert not dst.is_symlink() and dst.read_text(encoding="utf-8") == "b"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_link_failure_is_raised_on_posix(monkeypatch, tree, platform):
    no_symlinks(monkeypatch, platform)
    with pytest.raises(OSError):
        link_or_copy(tree / "src", tree / "out" / "src")


# --------------------------------------------------------------------------- ffmpeg concat list


def test_ffmpeg_concat_entry(tmp_path):
    assert ffmpeg_concat_entry(tmp_path / "a" / "b.mp4", tmp_path) == "file 'a/b.mp4'"
    assert ffmpeg_concat_entry(tmp_path / "it's.mp4", tmp_path / "list") == "file '../it'\\''s.mp4'"


def test_ffmpeg_concat_entry_windows_separators(monkeypatch):
    monkeypatch.setattr(_platform, "Path", PureWindowsPath)
    monkeypatch.setattr(_platform.os.path, "relpath", lambda path, base: "..\\clips\\it's.mp4")
    assert ffmpeg_concat_entry(Path("x"), Path("y")) == "file '../clips/it'\\''s.mp4'"


def test_ffmpeg_reads_the_entries(tmp_path):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    clips = tmp_path / "clips"
    clips.mkdir()
    parts = [clips / "one's.mp4", clips / "two.mp4"]
    for part in parts:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.2:r=10",
                        "-c:v", "mpeg4", str(part)], check=True)
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "all.txt").write_text("".join(ffmpeg_concat_entry(p, lists) + "\n" for p in parts), encoding="utf-8")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "all.txt", "-c", "copy",
                    "all.mp4"], cwd=lists, check=True)
    assert (lists / "all.mp4").stat().st_size > 0


# --------------------------------------------------------------------------- torch device


@pytest.mark.parametrize(("cuda", "device"), [(True, "cuda"), (False, "cpu")])
def test_default_torch_device(monkeypatch, cuda, device):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert default_torch_device() == device


def test_default_torch_device_never_mps(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_torch_device() == "cpu"


def test_import_pulls_in_neither_torch_nor_jax():
    code = ("import sys, extreme_motion_retargeting._platform; "
            "print(int('torch' in sys.modules), int('jax' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]
