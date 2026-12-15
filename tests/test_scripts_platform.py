"""The CLI scripts under macOS and Windows, simulated on the OS at hand: core pinning, memory caps and peak
memory in the HOI scripts, ffmpeg concat lists and spawned render workers in the dexterous videos, asset links
and upstream checkouts in the setup scripts, and UTF-8 text files in every script."""

from __future__ import annotations

import ast
import errno
import importlib.util
import os
import stat
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from emr import _platform, paths

SCRIPTS = paths.REPO_ROOT / "scripts"
CLI_FOLDERS = ("retarget", "eval", "visualize", "setup", "tools")
DEX5_LEFT = paths.ASSETS_DIR / "robots" / "unitree_dex5" / "Dex5-URDF-L"


def load(monkeypatch, rel: str, name: str):
    """``scripts/<rel>`` imported as the module ``name`` for the test."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def as_windows(monkeypatch) -> None:
    """Windows as the scripts see it: no CPU affinity call and no ``resource`` module."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    monkeypatch.setitem(sys.modules, "resource", None)


def without_symlink_privilege(monkeypatch) -> None:
    """Windows without Developer Mode or administrator rights: creating a symlink fails."""
    def refuse(*args, **kwargs):
        raise OSError(errno.EPERM, "A required privilege is not held by the client")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "symlink", refuse)


@pytest.fixture
def in_process(monkeypatch):
    """Keep a script's process-wide settings (torch threads, warning format) out of the test session."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(paths, "use_relative_warning_paths", lambda: None)


def clip_entries(n: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(name=f"c{k}", id=f"grab:s1/c{k}") for k in range(n)]


# --------------------------------------------------------------------------- HOI scripts


@pytest.mark.parametrize(("peak_bytes", "stored"), [(2.5 * 1024 * 1e6, 2.5), (None, None)])
def test_retarget_hoi_on_one_core_under_windows(monkeypatch, tmp_path, in_process, peak_bytes, stored):
    from emr.datasets import hoi_clips
    from emr.tasks import hoi as hoi_task

    cli = load(monkeypatch, "retarget/hoi.py", "emr_test_retarget_hoi")
    saved = []

    class Result:
        def __init__(self):
            self.timing, self.diagnostics, self.meta = {"solve_s": 1.0, "frames": 10, "fps": 10.0}, {}, {}

        def save(self, out):
            saved.append(self)
            return out / "c0.npz"

    monkeypatch.setattr(cli, "expand_clips", lambda items: clip_entries(1))
    monkeypatch.setattr(hoi_clips, "load_hoi_clip", lambda entry, **kw: SimpleNamespace(num_frames=10, meta={}))
    monkeypatch.setattr(
        hoi_task, "HOIRetargeter", lambda robot, config, method: SimpleNamespace(retarget=lambda clip: Result())
    )
    as_windows(monkeypatch)
    monkeypatch.setattr(_platform, "_windows_peak_working_set", lambda: peak_bytes)

    assert cli.main(["--clips", "c0", "--cores", "3", "--worker", "--out-dir", str(tmp_path)]) == 0
    assert len(saved) == 1
    assert saved[0].diagnostics["peak_rss_gb"] == (None if stored is None else pytest.approx(stored))


def test_eval_hoi_on_one_core_under_windows(monkeypatch, in_process):
    import emr.datasets.hoi_clips
    import emr.eval.hoi  # noqa: F401

    monkeypatch.setattr(sys, "path", list(sys.path))
    retarget_cli = load(monkeypatch, "retarget/hoi.py", "hoi")
    monkeypatch.setattr(retarget_cli, "expand_clips", lambda items: clip_entries(2))
    cli = load(monkeypatch, "eval/hoi.py", "emr_test_eval_hoi")
    scored = []
    monkeypatch.setattr(cli, "score", lambda args, entries: scored.append([e.name for e in entries]))
    as_windows(monkeypatch)

    assert cli.main(["--run", "emr=hoi/x", "--clips", "c0", "c1", "--cores", "2", "--worker"]) == 0
    assert scored == [["c0", "c1"]]


@pytest.fixture
def hoi_compare(monkeypatch, in_process):
    from emr.datasets import hoi_clips

    monkeypatch.setattr(sys, "path", list(sys.path))
    load(monkeypatch, "visualize/hoi.py", "hoi")
    monkeypatch.setattr(hoi_clips, "expand", lambda items: clip_entries(3))
    return load(monkeypatch, "visualize/hoi_compare.py", "emr_test_hoi_compare")


@pytest.fixture
def started(monkeypatch):
    """Worker commands the script starts; each worker exits at once with status 0."""
    commands = []

    def popen(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return commands


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_hoi_compare_rejects_memory_max_off_linux(monkeypatch, capsys, tmp_path, hoi_compare, started, platform):
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(SystemExit) as exc:
        hoi_compare.main(["--clips", "small", "--run", "a=x", "--out", str(tmp_path), "--cores", "0-1",
                          "--memory-max", "10G"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--memory-max" in err and "Linux" in err
    assert started == []


@pytest.mark.parametrize(("platform", "memory_max", "prefix"), [
    ("linux", "10G", ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=10G", "taskset", "-c"]),
    ("linux", None, ["taskset", "-c"]),
    ("darwin", None, []),
    ("win32", None, []),
])
def test_hoi_compare_worker_commands(monkeypatch, tmp_path, hoi_compare, started, platform, memory_max, prefix):
    """Linux keeps its per-clip core pinning and memory scope; macOS and Windows start the worker directly."""
    monkeypatch.setattr(sys, "platform", platform)
    argv = ["--clips", "small", "--run", "a=x", "--out", str(tmp_path), "--cores", "0-1"]
    assert hoi_compare.main(argv + (["--memory-max", memory_max] if memory_max else [])) == 0
    script = str((SCRIPTS / "visualize" / "hoi_compare.py").resolve())
    assert len(started) == 3
    for cmd in started:
        assert cmd[:len(prefix)] == prefix
        worker = cmd[len(prefix):]
        if prefix:
            core, *worker = worker
            assert core in ("0", "1")
        assert worker[:2] == [sys.executable, script] and worker[-4:-1] == ["--worker", "--clips", worker[-2]]


def test_hoi_compare_on_one_core_under_windows(monkeypatch, tmp_path, hoi_compare, started):
    rendered = []
    monkeypatch.setattr(
        hoi_compare, "render_clip", lambda clip_id, name, runs, out_dir, args: rendered.append(name) or "ok"
    )
    as_windows(monkeypatch)
    assert hoi_compare.main(["--clips", "small", "--run", "a=x", "--out", str(tmp_path), "--cores", "1"]) == 0
    assert rendered == ["c0", "c1", "c2"] and started == []


# --------------------------------------------------------------------------- dexterous videos


def test_profile_hoi_tiers_cores_over_every_online_cpu(monkeypatch):
    """Pinned to two E-cores (``taskset -c 16-17`` on a Core Ultra 7 265K), the core is still labelled E-core:
    the P-core tier comes from every online CPU, not from the affinity mask. ``--core auto`` stays inside the mask."""
    profile = load(monkeypatch, "tools/profile_hoi.py", "emr_test_profile_hoi")
    khz = {0: 6_800_000, 1: 6_900_000, 2: 6_500_000, 3: 6_500_000}
    monkeypatch.setattr(profile, "_online_cpus", lambda: sorted(khz))
    monkeypatch.setattr(profile, "_cpu_max_khz", khz.__getitem__)
    monkeypatch.setattr(profile, "_sample_core_busy_pct", lambda duration_s=0.25: {2: 50.0, 3: 5.0})
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3}, raising=False)
    assert profile._p_cores() == [0, 1]
    assert profile.resolve_core("auto") == 3
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 2, 3}, raising=False)
    assert profile.resolve_core("auto") == 1
    monkeypatch.setattr(profile, "_cpu_max_khz", lambda core: 0)  # no cpufreq: every core is one tier
    assert profile._p_cores() == [0, 1, 2, 3]


@pytest.fixture
def clips(tmp_path):
    """Two short MP4s in a folder with a space, one named with a quote and a non-ASCII letter."""
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    parts = [tmp_path / "my clips" / "it's ü.mp4", tmp_path / "my clips" / "two.mp4"]
    parts[0].parent.mkdir()
    for part in parts:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.2:r=10",
                        "-c:v", "mpeg4", str(part)], check=True)
    return parts


def test_concat_joins_clips_through_a_utf8_list(monkeypatch, tmp_path, clips):
    dexterous = load(monkeypatch, "visualize/dexterous.py", "emr_test_visualize_dexterous")
    out = tmp_path / "videos" / "all.mp4"
    out.parent.mkdir()
    dexterous.concat(clips, out)
    assert out.with_suffix(".txt").read_text(encoding="utf-8") == (
        "file '../my clips/it'\\''s ü.mp4'\n"
        "file '../my clips/two.mp4'\n")
    assert out.stat().st_size > max(p.stat().st_size for p in clips)


def test_concat_list_uses_forward_slashes_under_windows(monkeypatch, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    dexterous = load(monkeypatch, "visualize/dexterous.py", "emr_test_visualize_dexterous")
    monkeypatch.setattr(_platform, "Path", PureWindowsPath)
    monkeypatch.setattr(_platform.os.path, "relpath", lambda path, base: f"..\\my clips\\{Path(path).name}")
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: ran.append(cmd))
    out = tmp_path / "videos" / "all.mp4"
    out.parent.mkdir()
    dexterous.concat([tmp_path / "it's.mp4", tmp_path / "two.mp4"], out)
    assert out.with_suffix(".txt").read_text(encoding="utf-8") == (
        "file '../my clips/it'\\''s.mp4'\n"
        "file '../my clips/two.mp4'\n")
    assert len(ran) == 1


SPAWN = """
import multiprocessing, runpy, sys
multiprocessing.set_start_method("spawn")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("script", ["dexterous.py", "dexterous_bimanual.py"])
def test_render_workers_run_under_spawn(tmp_path, script):
    """macOS and Windows start pool workers with spawn: a worker imports the script afresh and unpickles
    ``render_clip`` and its arguments; a clip without a run comes back as an error row, and the script exits 1."""
    proc = subprocess.run(
        [sys.executable, "-c", SPAWN, str(SCRIPTS / "visualize" / script), "--run-dir", str(tmp_path),
         "--out-dir", str(tmp_path / "out"), "--clips", "no_such_clip"],
        cwd=paths.REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert proc.returncode == 1, proc.stderr
    assert "1/1 no_such_clip" in proc.stdout and "ERROR FileNotFoundError" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.parametrize(("rel", "name"), [("visualize/dexterous.py", "emr_test_render"),
                                           ("eval/compare_dexterous_runs.py", "emr_test_compare")])
def test_run_dirs_resolve_against_the_repository_or_the_outputs_root(monkeypatch, tmp_path, rel, name):
    """``scripts/retarget/dexterous.py`` prints its run dir relative to the outputs root; the render and compare
    scripts take that, an absolute path, or (as before) a path whose first folder is in the repository."""
    module = load(monkeypatch, rel, name)
    repo, outputs = tmp_path / "repo", tmp_path / "elsewhere" / "outputs"
    (repo / "outputs").mkdir(parents=True)
    monkeypatch.setattr(module, "REPO_ROOT", repo)
    monkeypatch.setattr(module, "OUTPUTS_DIR", outputs)
    assert module.resolve_dir("grab_to_robot_hand/grab_runs") == outputs / "grab_to_robot_hand" / "grab_runs"
    assert (
        module.resolve_dir("outputs/grab_to_robot_hand/grab_runs")
        == repo / "outputs" / "grab_to_robot_hand" / "grab_runs"
    )
    assert module.resolve_dir(tmp_path / "abs") == tmp_path / "abs"


@pytest.mark.parametrize("script", ["visualize/dexterous.py", "eval/compare_dexterous_runs.py"])
def test_a_missing_run_dir_is_a_usage_error(tmp_path, script):
    run = str(tmp_path / "no_such_runs")
    args = ["--run-dir", run] if script.startswith("visualize") else ["--run", f"emr={run}:contact_surface",
                                                                      "--out", str(tmp_path / "cmp")]
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *args], cwd=paths.REPO_ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert proc.returncode == 2 and "no such" in proc.stderr, proc.stdout + proc.stderr


# --------------------------------------------------------------------------- asset setup


@pytest.fixture
def fetch(monkeypatch, tmp_path):
    module = load(monkeypatch, "setup/fetch_assets.py", "emr_test_fetch_assets")
    monkeypatch.setattr(module, "ASSETS_DIR", tmp_path / "assets")
    return module


@pytest.fixture
def local_assets(tmp_path):
    """Another checkout's assets root holding the SHARPA Wave group."""
    hand = tmp_path / "other" / "assets" / "robots" / "sharpa_wave"
    hand.mkdir(parents=True)
    (hand / "right_sharpa_wave.urdf").write_text("<robot/>", encoding="utf-8")
    return tmp_path / "other" / "assets"


@pytest.fixture
def pinned_hand(monkeypatch, fetch):
    """The SHARPA Wave group with one pinned file, present and matching; the other groups keep their pins."""
    urdf = fetch.ASSETS_DIR / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf"
    urdf.parent.mkdir(parents=True)
    urdf.write_text("<robot/>", encoding="utf-8")
    monkeypatch.setitem(
        fetch.CHECKSUMS, "sharpa_wave", {"robots/sharpa_wave/right_sharpa_wave.urdf": fetch.sha256(urdf)}
    )
    return urdf


def test_check_passes_only_when_every_pinned_file_matches(monkeypatch, capsys, fetch, pinned_hand):
    """``--check`` exits 1 on a changed or missing file and on a group without pins (the check used to pass
    without checking anything)."""
    check = ["--groups", "sharpa_wave", "--no-download", "--check"]
    assert fetch.main(check) == 0
    assert "[check] passed: 1 ok, 0 failed (1 group)" in capsys.readouterr().out
    pinned_hand.write_text("<robot name='changed'/>", encoding="utf-8")
    assert fetch.main(check) == 1
    assert "right_sharpa_wave.urdf: CHECKSUM MISMATCH" in capsys.readouterr().out
    pinned_hand.unlink()
    assert fetch.main(check) == 1
    assert "right_sharpa_wave.urdf: missing" in capsys.readouterr().out
    monkeypatch.setitem(fetch.CHECKSUMS, "sharpa_wave", {})
    assert fetch.main(check) == 1
    assert "sharpa_wave: NO CHECKSUM PINNED" in capsys.readouterr().out
    # every group by default: the others are not in the empty assets root
    assert fetch.check(fetch.ASSETS_DIR) is False


def test_check_covers_every_group(fetch):
    assert set(fetch.CHECKSUMS) == set(fetch.GROUPS)
    assert all(fetch.CHECKSUMS[g] for g in fetch.GROUPS)


def link_from(fetch, capsys, root: Path, *extra: str) -> str:
    assert fetch.main(["--groups", "sharpa_wave", "--link-from", str(root), "--no-download", *extra]) == 0
    return capsys.readouterr().out.splitlines()[1]


def test_link_from_makes_a_relative_symlink(capsys, fetch, local_assets):
    dst = fetch.ASSETS_DIR / "robots" / "sharpa_wave"
    assert (
        link_from(fetch, capsys, local_assets)
        == "  symlink robots/sharpa_wave -> ../../other/assets/robots/sharpa_wave"
    )
    assert os.readlink(dst) == os.path.join("..", "..", "other", "assets", "robots", "sharpa_wave")
    assert (dst / "right_sharpa_wave.urdf").is_file()
    assert link_from(fetch, capsys, local_assets) == "  kept robots/sharpa_wave (exists; --force replaces it)"
    assert link_from(fetch, capsys, local_assets, "--force").startswith("  symlink robots/sharpa_wave -> ")


def test_link_from_copies_under_windows_without_links(monkeypatch, capsys, fetch, local_assets):
    """No symlink privilege, and ``mklink /J`` fails (a junction cannot point at a network share): a copy."""
    def mklink_fails(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    without_symlink_privilege(monkeypatch)
    monkeypatch.setattr(subprocess, "run", mklink_fails)
    dst = fetch.ASSETS_DIR / "robots" / "sharpa_wave"
    assert link_from(fetch, capsys, local_assets) == "  copy robots/sharpa_wave -> sharpa_wave"
    assert not os.path.islink(dst) and (dst / "right_sharpa_wave.urdf").read_text(encoding="utf-8") == "<robot/>"


def test_link_from_makes_a_junction_under_windows(monkeypatch, capsys, fetch, local_assets):
    without_symlink_privilege(monkeypatch)
    mklink = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: mklink.append(cmd[:4]))
    assert link_from(fetch, capsys, local_assets) == "  junction robots/sharpa_wave -> sharpa_wave"
    assert mklink == [["cmd", "/c", "mklink", "/J"]]


def fake_clone(monkeypatch, fetch, build) -> list[Path]:
    """``fetch.run`` with ``build(folder)`` in place of ``git clone``; returns the clone folders."""
    clones = []

    def run(cmd, cwd=None):
        if cmd[1] == "clone":
            clones.append(Path(cmd[-1]))
            build(clones[-1])
        return ""

    monkeypatch.setattr(fetch, "run", run)
    return clones


def agibot_x2_checkout(self_link: str):
    """The agibot_x2 checkout: ``meshes/meshes -> .`` as a symlink, or as the one-line file that git writes
    where it cannot make links (``core.symlinks=false`` on Windows); git's pack files are read-only."""
    def build(checkout: Path) -> None:
        meshes = checkout / "X2_URDF-v1.4.0" / "meshes"
        meshes.mkdir(parents=True)
        (meshes / "pelvis.stl").write_bytes(b"solid")
        if self_link == "symlink":
            (meshes / "meshes").symlink_to(".", target_is_directory=True)
        else:
            (meshes / "meshes").write_text(".", encoding="utf-8")
        (checkout / "LICENSE").write_text("MulanPSL-2.0", encoding="utf-8")
        pack = checkout / ".git" / "objects" / "pack" / "pack-0.pack"
        pack.parent.mkdir(parents=True)
        pack.write_bytes(b"PACK")
        pack.chmod(0o444)

    return build


def read_only_files_resist_deletion(monkeypatch) -> None:
    """Windows refuses to delete a read-only file."""
    unlink = os.unlink

    def windows_unlink(path, *, dir_fd=None):
        if not os.lstat(path, dir_fd=dir_fd).st_mode & stat.S_IWUSR:
            raise PermissionError(errno.EACCES, "Access is denied", path)
        unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", windows_unlink)


@pytest.mark.parametrize("self_link", ["symlink", "file"])
def test_download_copies_the_self_link_and_removes_the_clone(monkeypatch, capsys, fetch, self_link):
    clones = fake_clone(monkeypatch, fetch, agibot_x2_checkout(self_link))
    read_only_files_resist_deletion(monkeypatch)
    fetch.download_sparse("agibot_x2", fetch.ASSETS_DIR, force=False)
    dst = fetch.ASSETS_DIR / "robots" / "agibot_x2"
    assert (dst / "meshes" / "pelvis.stl").read_bytes() == b"solid"
    if self_link == "symlink":
        assert os.readlink(dst / "meshes" / "meshes") == "."
    else:
        assert (dst / "meshes" / "meshes").read_text(encoding="utf-8") == "."
    assert (dst / "LICENSE").is_file()
    assert "Commit: 575cc6b988f976c23550e0db85aa1e5475d3652d" in (dst / "SOURCE.txt").read_text(encoding="utf-8")
    assert len(clones) == 1 and not clones[0].parent.exists()
    assert capsys.readouterr().out == "  fetched robots/agibot_x2\n"


def limx_oli_checkout(checkout: Path) -> None:
    """The LimX Oli checkout: ``HU_D04_description`` with ``package://`` mesh URIs, the repository's LICENSE."""
    desc = checkout / "HU_D04_description"
    for part in ("urdf", "meshes", "xml"):
        (desc / part).mkdir(parents=True)
    (desc / "meshes" / "base_link.STL").write_bytes(b"solid")
    (desc / "xml" / "HU_D04_01.xml").write_text("<mujoco/>", encoding="utf-8")
    (desc / "urdf" / "HU_D04_01.urdf").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<robot name="HU_D04_01">\n  <link name="base_link"><visual><geometry>'
        '<mesh filename="package://HU_D04_description/meshes/base_link.STL"/></geometry></visual></link>\n</robot>\n',
        encoding="utf-8")
    (checkout / "LICENSE").write_text("Apache-2.0", encoding="utf-8")


def test_download_limx_oli_checks_out_three_folders_and_derives_a_relative_urdf(monkeypatch, capsys, fetch):
    commands = []

    def run(cmd, cwd=None):
        commands.append(cmd)
        if cmd[1] == "clone":
            limx_oli_checkout(Path(cmd[-1]))
        return ""

    monkeypatch.setattr(fetch, "run", run)
    fetch.download_sparse("limx_oli", fetch.ASSETS_DIR, force=False)
    # the URDF, mesh and MJCF folders only (the upstream folder also holds about 100 MB of USD files)
    assert ["git", "sparse-checkout", "set", "HU_D04_description/urdf", "HU_D04_description/meshes",
            "HU_D04_description/xml", "/LICENSE"] in commands
    dst = fetch.ASSETS_DIR / "robots" / "limx_oli"
    upstream = (dst / "urdf" / "HU_D04_01.urdf").read_text(encoding="utf-8")
    derived = (dst / "urdf" / "HU_D04_01_emr.urdf").read_text(encoding="utf-8")
    assert 'filename="../meshes/base_link.STL"' in derived and 'filename="package://' not in derived
    assert derived.startswith('<?xml version="1.0" encoding="utf-8"?>\n<!-- Derived by EMR')
    assert derived.split("-->\n", 1)[1] == upstream.split("?>\n", 1)[1].replace("package://HU_D04_description/", "../")
    assert (dst / "urdf" / derived.split('filename="')[1].split('"')[0]).resolve() == (
        dst / "meshes" / "base_link.STL").resolve()
    source = (dst / "SOURCE.txt").read_text(encoding="utf-8")
    assert source.startswith("Source: github.com/limxdynamics/humanoid-description (HU_D04_description/urdf, "
                             "HU_D04_description/meshes, HU_D04_description/xml)\n"
                             "Commit: cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30\nLicense: Apache-2.0 (see LICENSE)\n")
    assert "EMR uses urdf/HU_D04_01_emr.urdf, derived from urdf/HU_D04_01.urdf (1 mesh URIs" in source
    assert (dst / "LICENSE").read_text(encoding="utf-8") == "Apache-2.0"
    assert capsys.readouterr().out == "  fetched robots/limx_oli\n"
    # without package:// mesh URIs the upstream URDF is not what the derivation expects
    (dst / "urdf" / "HU_D04_01.urdf").write_text('<robot name="HU_D04_01"/>', encoding="utf-8")
    with pytest.raises(RuntimeError, match="package://HU_D04_description/"):
        fetch.derive_limx_oli_urdf(dst)


def test_download_unitree_checks_out_the_licence(monkeypatch, capsys, fetch):
    """A sparse checkout (git's default non-cone mode) holds only the paths it names: LICENSE must be one of them."""
    sparse = []

    def run(cmd, cwd=None):
        if cmd[1:3] == ["sparse-checkout", "set"]:
            sparse.extend(cmd[3:])
        elif cmd[1] == "checkout":
            for rel in sparse:
                if rel == "LICENSE":
                    (Path(cwd) / rel).write_text("BSD-3-Clause", encoding="utf-8")
                else:
                    (Path(cwd) / rel).mkdir(parents=True)
                    (Path(cwd) / rel / "robot.urdf").write_text("<robot/>", encoding="utf-8")
        return ""

    monkeypatch.setattr(fetch, "run", run)
    fetch.download_unitree(fetch.ASSETS_DIR, force=False)
    assert "LICENSE" in sparse
    for d in fetch.GROUPS["unitree_ros"].items:
        assert (fetch.ASSETS_DIR / d / "robot.urdf").is_file()
        assert (fetch.ASSETS_DIR / d / "LICENSE").read_text(encoding="utf-8") == "BSD-3-Clause"
    assert capsys.readouterr().out.count("  fetched robots/unitree_") == len(fetch.GROUPS["unitree_ros"].items)


def test_force_download_removes_a_junction_not_its_target(monkeypatch, tmp_path, fetch):
    """A junction is not a symlink to ``Path.is_symlink`` and ``shutil.rmtree`` refuses it; ``--force``
    removes the link and leaves the folder it points at."""
    shared = tmp_path / "shared" / "agibot_x2"
    shared.mkdir(parents=True)
    (shared / "keep.stl").write_bytes(b"keep")
    dst = fetch.ASSETS_DIR / "robots" / "agibot_x2"
    dst.parent.mkdir(parents=True)
    dst.symlink_to(shared, target_is_directory=True)
    is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: False if self == dst else is_symlink(self))
    monkeypatch.setattr(_platform, "_is_junction", lambda path: Path(path) == dst)
    fake_clone(monkeypatch, fetch, agibot_x2_checkout("file"))

    fetch.download_sparse("agibot_x2", fetch.ASSETS_DIR, force=True)
    assert (shared / "keep.stl").read_bytes() == b"keep" and sorted(p.name for p in shared.iterdir()) == ["keep.stl"]
    assert not os.path.islink(dst) and (dst / "meshes" / "pelvis.stl").is_file()


@pytest.mark.skipif(not DEX5_LEFT.is_dir(), reason="fetch the Dex5-1 hand (scripts/setup/fetch_assets.py)")
@pytest.mark.parametrize("windows", [False, True])
def test_derive_dex5_replaces_a_meshes_folder(monkeypatch, tmp_path, windows):
    """A ``meshes`` folder left by a run without symlinks is replaced: by a relative symlink to the vendor
    meshes, or by a copy of them under Windows without links."""
    pytest.importorskip("trimesh")
    derive_dex5 = load(monkeypatch, "setup/derive_dex5.py", "emr_test_derive_dex5")
    assets = tmp_path / "assets"
    (assets / "robots").mkdir(parents=True)
    (assets / "robots" / "unitree_dex5").symlink_to(DEX5_LEFT.parent, target_is_directory=True)
    monkeypatch.setattr(derive_dex5, "ASSETS_DIR", assets)
    meshes = assets / "robots" / "unitree_dex5_emr" / "Dex5-URDF-L" / "meshes"
    meshes.mkdir(parents=True)
    (meshes / "stale.STL").write_bytes(b"stale")
    if windows:
        without_symlink_privilege(monkeypatch)

    derive_dex5.derive("left", assets / "robots" / "unitree_dex5", assets / "robots" / "unitree_dex5_emr")
    assert sorted(p.name for p in meshes.iterdir()) == sorted(p.name for p in (DEX5_LEFT / "meshes").iterdir())
    if windows:
        assert not os.path.islink(meshes)
    else:
        assert os.readlink(meshes) == os.path.join("..", "..", "unitree_dex5", "Dex5-URDF-L", "meshes")


# --------------------------------------------------------------------------- every CLI script


def cli_scripts() -> list[Path]:
    return sorted(p for folder in CLI_FOLDERS for p in (SCRIPTS / folder).rglob("*.py"))


def text_io_without_encoding(tree: ast.AST) -> list[int]:
    """Lines of ``read_text`` / ``write_text``, text-mode ``open`` and text-mode subprocess calls that leave
    the encoding to the locale (cp1252 and the like on Windows)."""
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        keywords = {k.arg: k.value for k in node.keywords}
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
        mode = node.args[1] if len(node.args) > 1 else keywords.get("mode")
        text = (name in ("read_text", "write_text")
                or (isinstance(func, ast.Name) and name == "open"
                    and not (isinstance(mode, ast.Constant) and "b" in str(mode.value)))
                or any(isinstance(keywords.get(k), ast.Constant) and keywords[k].value is True
                       for k in ("text", "universal_newlines")))
        if text and "encoding" not in keywords:
            lines.append(node.lineno)
    return sorted(set(lines))


def linux_only(tree: ast.AST) -> list[int]:
    """Lines that call Linux-only process APIs or tools instead of ``emr._platform``."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("sched_setaffinity", "getrusage"):
            lines.append(node.lineno)
        elif isinstance(node, ast.Import) and any(a.name in ("resource", "fcntl") for a in node.names):
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module in ("resource", "fcntl"):
            lines.append(node.lineno)
        elif isinstance(node, ast.Constant) and node.value in ("taskset", "systemd-run"):
            lines.append(node.lineno)
    return sorted(set(lines))


@pytest.mark.parametrize("check", [text_io_without_encoding, linux_only])
def test_cli_scripts_are_portable(check):
    found = {p.relative_to(paths.REPO_ROOT).as_posix(): check(ast.parse(p.read_text(encoding="utf-8")))
             for p in cli_scripts()}
    assert {p: lines for p, lines in found.items() if lines} == {}


def test_portability_checks_catch_the_old_calls():
    old = ast.parse("import os, resource\n"
                    "os.sched_setaffinity(0, [1])\n"
                    "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
                    "cmd = ['taskset', '-c', '0', 'python']\n"
                    "text = path.read_text()\n"
                    "path.write_text('x', encoding='utf-8')\n"
                    "out = subprocess.run(['git'], capture_output=True, text=True)\n"
                    "with open(path) as f, open(path, 'rb') as g, open(path, 'w', encoding='utf-8') as h:\n"
                    "    pass\n")
    assert text_io_without_encoding(old) == [5, 7, 8]
    assert linux_only(old) == [1, 2, 3, 4]


def test_fit_thumb_map_default_manifest_exists(monkeypatch):
    from emr.datasets.grab import read_manifest

    mod = load(monkeypatch, "setup/fit_thumb_map.py", "emr_test_fit_thumb_map")
    assert mod.DEFAULT_MANIFEST.is_file()
    assert len(read_manifest(mod.DEFAULT_MANIFEST)) > 0


def test_checkout_disables_autocrlf_and_preserves_lf(monkeypatch, fetch, tmp_path):
    commands = []

    with monkeypatch.context() as mp:
        mp.setattr(fetch, "run", lambda cmd, cwd=None: (commands.append(cmd), "")[1])
        fetch._checkout("https://example.invalid/repo.git", "deadbeef", tmp_path / "dst")
    clone_cmd = next(c for c in commands if c[:2] == ["git", "clone"])
    assert "core.autocrlf=false" in clone_cmd

    # End-to-end check against a local git repo with autocrlf=true forced via git env config.
    origin = tmp_path / "origin"
    origin.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    subprocess.run(["git", "init", "-q"], cwd=origin, check=True, env=git_env)
    subprocess.run(["git", "config", "uploadpack.allowFilter", "true"], cwd=origin, check=True, env=git_env)
    (origin / "model.xml").write_bytes(b"<mujoco>\n  <worldbody/>\n</mujoco>\n")
    subprocess.run(["git", "add", "model.xml"], cwd=origin, check=True, env=git_env)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=origin, check=True, env=git_env)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin, check=True, capture_output=True, text=True
    ).stdout.strip()
    # Global config with autocrlf=true simulates Git for Windows' system default; the clone's local
    # core.autocrlf=false must override it during checkout.
    global_cfg = tmp_path / "gitconfig"
    global_cfg.write_text("[core]\n\tautocrlf = true\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_cfg))
    checked_out = tmp_path / "checked_out"
    fetch._checkout(origin.as_uri(), commit, checked_out)
    assert (checked_out / "model.xml").read_bytes() == b"<mujoco>\n  <worldbody/>\n</mujoco>\n"
