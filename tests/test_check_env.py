"""scripts/setup/check_env.py: the report and exit code for fixed Linux, macOS and Windows environments, the
nvidia-smi probe, and one real run on this machine."""

from __future__ import annotations

import importlib.util
import json
import platform
import re
import subprocess
import sys

import pytest

from extreme_motion_retargeting import paths

SCRIPT = paths.REPO_ROOT / "scripts" / "setup" / "check_env.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("emr_scripts_setup_check_env", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ce = _load_script()
GPU = "NVIDIA GeForce RTX 4090, 566.36"
MISSING = ce.Found(error="ModuleNotFoundError: No module named 'x'")
ROW = re.compile(r"^  (ok|warn|fail) +(\S+(?: \S+)*) {2,}(.*)$")


def make_env(system="Linux", machine="x86_64", python="3.11.9", gpus=(), cuda="12.8", cuda_available=False,
             geometry_device=None, **packages):
    torch_version = f"2.11.0+cu{cuda.replace('.', '')}" if cuda else "2.11.0"
    found = {
        "emr": ce.Found("0.1.2"),
        "torch": ce.Found(torch_version, info={"cuda": cuda, "cuda_available": cuda_available,
                                               "device": "cuda" if cuda_available else "cpu"}),
        "jax": ce.Found("0.10.2", info={"backend": "cpu", "float64": True}),
        "elastiqp": ce.Found("0.2.1"),
        "frax": ce.Found("0.2.0"),
        "mujoco": ce.Found("3.3.7"),
        "imageio-ffmpeg": ce.Found("0.8.1", info={"ffmpeg": "ffmpeg-v7.1"}),
    }
    found.update({name.replace("_", "-"): value for name, value in packages.items()})
    return ce.Environment(system, machine, python, tuple(gpus), geometry_device, found)


def run(monkeypatch, capsys, environment, *argv):
    monkeypatch.setattr(ce, "probe", lambda: environment)
    code = ce.main(list(argv))
    return code, capsys.readouterr().out


def rows(out):
    """``{check name: (status, detail)}`` of a text report."""
    return {match[2]: (match[1], match[3]) for match in map(ROW.match, out.splitlines()) if match}


def setup_section(out, os_name):
    _, _, tail = out.partition(f"Set-up on {os_name}:\n")
    assert tail, out
    return tail


def test_linux_with_a_gpu_uses_cuda_torch(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(gpus=[GPU], cuda_available=True))
    checks = rows(out)
    assert code == 0
    assert checks["platform"] == ("ok", "Linux x86_64")
    assert checks["torch"] == ("ok", "2.11.0+cu128, CUDA 12.8 build, CUDA available")
    assert checks["torch device"][1].startswith("cuda for preprocessing and video rendering")
    assert checks["nvidia gpu"] == ("ok", GPU)
    assert "cuda" not in checks
    assert ce.SYNC in setup_section(out, "Linux")
    assert ce.CUDA_OPT_IN not in out
    assert out.rstrip().endswith("All required checks passed.")


def test_linux_arm64_is_supported(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(machine="aarch64"))
    assert code == 0
    assert rows(out)["platform"] == ("ok", "Linux arm64")


def test_linux_gpu_that_torch_cannot_use_points_at_the_driver(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(gpus=[GPU], cuda_available=False))
    status, detail = rows(out)["cuda"]
    assert code == 0
    assert status == "warn" and "driver supports CUDA 12.8" in detail


def test_linux_gpu_with_cpu_torch_asks_for_the_locked_cuda_build(monkeypatch, capsys):
    _, out = run(monkeypatch, capsys, make_env(gpus=[GPU], cuda=None))
    status, detail = rows(out)["cuda"]
    assert status == "warn" and ce.SYNC in detail


def test_geometry_device_override_is_reported(monkeypatch, capsys):
    _, out = run(monkeypatch, capsys, make_env(geometry_device="cpu"))
    assert "mesh inside tests on cpu (EMR_GEOMETRY_DEVICE)" in rows(out)["torch device"][1]


def test_macos_apple_silicon_is_fixed_to_cpu_torch(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(system="Darwin", machine="arm64", cuda=None))
    checks = rows(out)
    assert code == 0
    assert checks["platform"] == ("ok", "macOS arm64")
    assert checks["torch"] == ("ok", "2.11.0, CPU build, CUDA not available")
    assert checks["torch device"][1].startswith("cpu, fixed on macOS")
    assert "MPS" in checks["torch device"][1] and "float64" in checks["torch device"][1]
    assert "cuda" not in checks
    assert "CPU only (fixed on macOS)" in setup_section(out, "macOS")
    assert ce.CUDA_OPT_IN not in out and "UV_NO_SYNC" not in out


def test_windows_gpu_with_cpu_torch_prints_the_cuda_opt_in(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(system="Windows", machine="AMD64", gpus=[GPU], cuda=None))
    checks = rows(out)
    assert code == 0
    assert checks["platform"] == ("ok", "Windows x86_64")
    assert checks["torch"][1] == "2.11.0, CPU build, CUDA not available"
    assert checks["nvidia gpu"] == ("ok", GPU)
    assert checks["cuda"][0] == "ok" and "torch is the CPU build (the Windows default)" in checks["cuda"][1]
    setup = setup_section(out, "Windows")
    assert ce.SYNC in setup and "CPU build (the Windows default)" in setup
    assert 'uv pip install --reinstall --torch-backend cu128 "torch==2.11.0"' in setup
    assert "uv run --no-sync" in setup and "UV_NO_SYNC=1" in setup and '$env:UV_NO_SYNC = "1"' in setup
    assert out.isascii()


def test_windows_without_a_gpu_stays_on_cpu_torch(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(system="Windows", machine="AMD64", cuda=None))
    assert code == 0
    assert "cuda" not in rows(out)
    assert "CPU build (the Windows default)" in setup_section(out, "Windows")
    assert ce.CUDA_OPT_IN not in out and "UV_NO_SYNC" not in out


def test_windows_cuda_torch_keeps_the_no_sync_hint(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys,
                    make_env(system="Windows", machine="AMD64", gpus=[GPU], cuda_available=True))
    assert code == 0
    assert rows(out)["cuda"] == ("ok", "torch is the CUDA build (the Windows opt-in) and uses the GPU")
    setup = setup_section(out, "Windows")
    assert "torch is the CUDA build" in setup and "uv run --no-sync" in setup
    assert ce.CUDA_OPT_IN not in setup


def test_windows_cuda_torch_without_a_gpu_warns(monkeypatch, capsys):
    _, out = run(monkeypatch, capsys, make_env(system="Windows", machine="AMD64"))
    status, detail = rows(out)["cuda"]
    assert status == "warn" and ce.SYNC in detail


@pytest.mark.parametrize("system, machine, shown, why", [
    ("Darwin", "x86_64", "macOS x86_64", "Apple Silicon"),
    ("Windows", "ARM64", "Windows arm64", "Windows x86_64"),
    ("FreeBSD", "amd64", "FreeBSD x86_64", "Linux (x86_64 or arm64)"),
])
def test_unsupported_platforms_warn(monkeypatch, capsys, system, machine, shown, why):
    code, out = run(monkeypatch, capsys, make_env(system=system, machine=machine, cuda=None))
    status, detail = rows(out)["platform"]
    assert code == 0
    assert status == "warn" and detail.startswith(f"{shown} is not supported") and why in detail
    setup = out.split("Set-up on ")[1]
    assert "This platform is not supported" in setup and ce.SYNC not in setup


def test_missing_optional_extras_warn_but_pass(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys, make_env(mujoco=MISSING, imageio_ffmpeg=MISSING))
    checks = rows(out)
    assert code == 0
    assert checks["mujoco"] == ("warn", "not installed (optional): add --extra eval")
    assert checks["imageio-ffmpeg"] == ("warn", "not installed (optional): add --extra vis")
    assert out.rstrip().endswith("All required checks passed.")


@pytest.mark.parametrize("broken, name", [
    ({"emr": MISSING}, "emr"),
    ({"torch": ce.Found(error="ImportError: DLL load failed")}, "torch"),
    ({"jax": MISSING}, "jax"),
    ({"jax": ce.Found("0.10.2", info={"backend": "cpu", "float64": False})}, "jax"),
    ({"elastiqp": MISSING}, "elastiqp"),
    ({"frax": MISSING}, "frax"),
    ({"python": "3.13.1"}, "python"),
    ({"python": "3.10.14"}, "python"),
])
def test_a_failing_required_check_exits_with_1(monkeypatch, capsys, broken, name):
    code, out = run(monkeypatch, capsys, make_env(**broken))
    assert code == 1
    assert rows(out)[name][0] == "fail"
    assert out.rstrip().endswith(f"Required checks failed: {name}.")


def test_json_report(monkeypatch, capsys):
    code, out = run(monkeypatch, capsys,
                    make_env(system="Windows", machine="AMD64", gpus=[GPU], cuda=None, mujoco=MISSING), "--json")
    report = json.loads(out)
    assert code == 0 and report["ok"] is True
    assert report["environment"]["system"] == "Windows" and report["environment"]["gpus"] == [GPU]
    assert report["environment"]["packages"]["torch"]["info"]["cuda"] is None
    statuses = {check["name"]: check["status"] for check in report["checks"]}
    assert statuses["platform"] == "ok" and statuses["mujoco"] == "warn" and statuses["cuda"] == "ok"
    assert any(ce.CUDA_OPT_IN in entry for entry in report["setup"])

    code, out = run(monkeypatch, capsys, make_env(python="3.13.0"), "--json")
    assert code == 1 and json.loads(out)["ok"] is False


def test_nvidia_smi_probe_never_raises(monkeypatch):
    monkeypatch.setattr(ce.shutil, "which", lambda name: None)
    assert ce.nvidia_gpus() == ()

    monkeypatch.setattr(ce.shutil, "which", lambda name: "nvidia-smi")
    for error in (subprocess.TimeoutExpired("nvidia-smi", 10), subprocess.CalledProcessError(9, "nvidia-smi"),
                  FileNotFoundError("nvidia-smi")):
        def fail(*args, error=error, **kwargs):
            raise error
        monkeypatch.setattr(ce.subprocess, "run", fail)
        assert ce.nvidia_gpus() == ()

    listed = subprocess.CompletedProcess([], 0, stdout=f"{GPU}\n\nNVIDIA A100, 550.54\n")
    monkeypatch.setattr(ce.subprocess, "run", lambda *args, **kwargs: listed)
    assert ce.nvidia_gpus() == (GPU, "NVIDIA A100, 550.54")


def test_real_run_on_this_machine():
    done = subprocess.run([sys.executable, str(SCRIPT), "--json"], cwd=paths.REPO_ROOT, capture_output=True,
                          encoding="utf-8", timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout)
    assert report["ok"] is True
    env = report["environment"]
    assert env["system"] == platform.system() and env["python"] == platform.python_version()
    assert env["packages"]["jax"]["info"] == {"backend": "cpu", "float64": True}
    torch = env["packages"]["torch"]
    assert torch["version"].startswith("2.11.0")
    assert torch["info"]["device"] == ("cuda" if torch["info"]["cuda_available"] else "cpu")
    if platform.system() == "Darwin":
        assert torch["info"]["cuda"] is None
    names = [check["name"] for check in report["checks"]]
    assert names[:3] == ["platform", "python", "emr"] and "frax" in names
    assert not [check for check in report["checks"] if check["status"] == "fail"]
