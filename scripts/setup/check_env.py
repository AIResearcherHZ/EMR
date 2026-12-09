"""Check that this machine can run EMR, and print the set-up command for its OS."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SYNC = "uv sync --python 3.11 --extra vis --extra eval"
CUDA_OPT_IN = 'uv pip install --reinstall --torch-backend cu128 "torch==2.11.0"'
SUPPORTED = {("Linux", "x86_64"), ("Linux", "arm64"), ("Darwin", "arm64"), ("Windows", "x86_64")}
SUPPORTED_TEXT = "Linux (x86_64 or arm64), macOS on Apple Silicon or Windows x86_64"
NO_SYNC = (
    'run with `uv run --no-sync ...` or set UV_NO_SYNC=1 (PowerShell: $env:UV_NO_SYNC = "1"); a plain `uv run` or `uv '
    "sync` installs the CPU build again."
)
MACHINES = {"amd64": "x86_64", "x86_64": "x86_64", "aarch64": "arm64", "arm64": "arm64"}
OS_NAMES, EXTRAS = (
    {"Linux": "Linux", "Darwin": "macOS", "Windows": "Windows"},
    {"mujoco": "eval", "imageio-ffmpeg": "vis"},
)


@dataclass(frozen=True)
class Found:
    version: str | None = None
    error: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Environment:
    system: str
    machine: str
    python: str
    gpus: tuple[str, ...]
    geometry_device: str | None
    packages: dict[str, Found]


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _probe(dist: str, module: str, details=None) -> Found:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded = importlib.import_module(module)
            info = details(loaded) if details else {}
        return Found(version=importlib.metadata.version(dist), info=info)
    except Exception as exc:
        text = str(exc).strip()
        return Found(error=f"{type(exc).__name__}: {text.splitlines()[0]}" if text else type(exc).__name__)


def _torch_details(torch) -> dict[str, Any]:
    from extreme_motion_retargeting._platform import default_torch_device

    return {"cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "device": default_torch_device()}


def _jax_details(jax) -> dict[str, Any]:
    from extreme_motion_retargeting.solvers.jax_setup import enable_x64

    enable_x64()
    return {"backend": jax.default_backend(), "float64": str(jax.dtypes.canonicalize_dtype(float)) == "float64"}


def nvidia_gpus() -> tuple[str, ...]:
    """``name, driver version`` of each NVIDIA GPU that ``nvidia-smi`` lists; empty when it is absent or fails."""
    if (exe := shutil.which("nvidia-smi")) is None:
        return ()
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(line.strip() for line in out.stdout.splitlines() if line.strip())


def probe() -> Environment:
    """Inspect this machine. JAX is set up as EMR's solvers set it up (CPU, float64) before it is imported."""
    try:
        from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env

        configure_jax_env()
    except ImportError:
        pass
    pkgs = {
        "emr": _probe("extreme_motion_retargeting", "extreme_motion_retargeting"),
        "torch": _probe("torch", "torch", _torch_details),
        "jax": _probe("jax", "jax", _jax_details),
        "elastiqp": _probe("elastiqp", "elastiqp.jax"),
        "frax": _probe("frax", "frax.ik"),
        "mujoco": _probe("mujoco", "mujoco"),
        "imageio-ffmpeg": _probe(
            "imageio-ffmpeg", "imageio_ffmpeg", lambda m: {"ffmpeg": Path(m.get_ffmpeg_exe()).name}
        ),
    }
    return Environment(
        platform.system(),
        platform.machine(),
        platform.python_version(),
        nvidia_gpus(),
        os.environ.get("EMR_GEOMETRY_DEVICE"),
        pkgs,
    )


def _arch(env: Environment) -> str:
    return MACHINES.get(env.machine.lower(), env.machine)


def _os_name(env: Environment) -> str:
    return OS_NAMES.get(env.system, env.system)


def platform_check(env: Environment) -> Check:
    name = f"{_os_name(env)} {_arch(env)}"
    if (env.system, _arch(env)) in SUPPORTED:
        return Check("platform", "ok", name)
    why = (
        "JAX and torch have no macOS x86_64 wheels; use a Mac with Apple Silicon"
        if env.system == "Darwin"
        else (
            "JAX and torch have no Windows ARM64 wheels; use Windows x86_64"
            if env.system == "Windows"
            else f"use {SUPPORTED_TEXT}"
        )
    )
    return Check("platform", "warn", f"{name} is not supported: {why}")


def python_check(env: Environment) -> Check:
    major, minor = (int(part) for part in env.python.split(".")[:2])
    return (
        Check("python", "ok", env.python)
        if (3, 11) <= (major, minor) < (3, 13)
        else Check("python", "fail", f"{env.python}: EMR needs Python 3.11 or 3.12 ({SYNC})")
    )


def _cuda_check(env: Environment, cuda_build: bool, available: bool) -> Check | None:
    if env.system == "Darwin":
        return None
    if env.gpus and cuda_build and not available:
        return Check(
            "cuda",
            "warn",
            "an NVIDIA GPU is present but torch cannot use it: check that the driver supports CUDA 12.8 (nvidia-smi "
            "shows the highest CUDA version it supports)",
        )
    if env.system != "Windows":
        return (
            Check("cuda", "warn", f"an NVIDIA GPU is present but torch is the CPU build: run {SYNC}")
            if (env.gpus and not cuda_build)
            else None
        )
    if env.gpus and not cuda_build:
        return Check(
            "cuda",
            "ok",
            "NVIDIA GPU present, torch is the CPU build (the Windows default); the CUDA build is an opt-in, see the "
            "set-up below",
        )
    if cuda_build and available:
        return Check("cuda", "ok", "torch is the CUDA build (the Windows opt-in) and uses the GPU")
    return (
        Check(
            "cuda", "warn", f"torch is the CUDA build but no NVIDIA GPU was found: {SYNC} installs the CPU build again"
        )
        if cuda_build
        else None
    )


def torch_checks(env: Environment) -> list[Check]:
    torch = env.packages["torch"]
    if torch.version is None:
        return [Check("torch", "fail", f"not importable: {torch.error} ({SYNC})")]
    cuda, available = torch.info["cuda"], torch.info["cuda_available"]
    checks = [
        Check(
            "torch",
            "ok",
            f"{torch.version}, {f'CUDA {cuda} build' if cuda else 'CPU build'}, CUDA "
            f"{'available' if available else 'not available'}",
        )
    ]
    device = (
        "cpu, fixed on macOS: EMR computes in float64, which Apple's MPS does not support"
        if env.system == "Darwin"
        else (
            f"{torch.info['device']} for preprocessing and video rendering; the solver always runs on the CPU"
            + (f"; mesh inside tests on {env.geometry_device} (EMR_GEOMETRY_DEVICE)" if env.geometry_device else "")
        )
    )
    checks.append(Check("torch device", "ok", device))
    return checks + ([c] if (c := _cuda_check(env, bool(cuda), available)) else [])


def jax_check(env: Environment) -> Check:
    jax = env.packages["jax"]
    if jax.version is None:
        return Check("jax", "fail", f"not importable: {jax.error} ({SYNC})")
    backend, x64 = jax.info["backend"], jax.info["float64"]
    detail = f"{jax.version}, {backend} backend, float64 {'on' if x64 else 'off'}"
    return (
        Check("jax", "fail", f"{detail}: EMR's solvers need float64")
        if not x64
        else (
            Check("jax", "warn", f"{detail}: EMR's solvers run on the CPU; unset JAX_PLATFORMS")
            if backend != "cpu"
            else Check("jax", "ok", detail)
        )
    )


def package_check(env: Environment, name: str) -> Check:
    found, extra = env.packages[name], EXTRAS.get(name)
    if found.version is None:
        return (
            Check(name, "warn", f"not installed (optional): add --extra {extra}")
            if extra
            else Check(name, "fail", f"not importable: {found.error} ({SYNC})")
        )
    return Check(
        name,
        "ok",
        found.version
        + (f", {found.info['ffmpeg']}" if "ffmpeg" in found.info else "")
        + (f" ({extra} extra)" if extra else ""),
    )


def evaluate(env: Environment) -> list[Check]:
    gpu = Check(
        "nvidia gpu", "ok", "; ".join(env.gpus) if env.gpus else "none found (not needed: the solver runs on the CPU)"
    )
    return [
        platform_check(env),
        python_check(env),
        package_check(env, "emr"),
        *torch_checks(env),
        gpu,
        jax_check(env),
        *(package_check(env, k) for k in ("elastiqp", "frax", "mujoco", "imageio-ffmpeg")),
    ]


def setup_lines(env: Environment) -> list[str]:
    if (env.system, _arch(env)) not in SUPPORTED:
        return [f"This platform is not supported: use {SUPPORTED_TEXT}."]
    if env.system == "Linux":
        return [SYNC, "torch 2.11.0+cu128: preprocessing and video rendering use an NVIDIA GPU when there is one."]
    if env.system == "Darwin":
        return [SYNC, "torch 2.11.0, CPU only (fixed on macOS)."]
    lines, torch = [SYNC, "torch 2.11.0, CPU build (the Windows default)."], env.packages["torch"]
    if torch.version is not None and bool(torch.info["cuda"]):
        lines.append(f"torch is the CUDA build: {NO_SYNC}")
    elif env.gpus:
        lines += [
            "Optional, to use the NVIDIA GPU for preprocessing and video rendering:",
            f"  {CUDA_OPT_IN}",
            f"  then {NO_SYNC}",
        ]
    return lines


def failed(checks: list[Check]) -> list[str]:
    return [c.name for c in checks if c.status == "fail"]


def report_text(env: Environment, checks: list[Check]) -> str:
    w, bad = max(len(c.name) for c in checks), failed(checks)
    return "\n".join(
        [
            f"EMR environment check ({_os_name(env)} {env.machine}, Python {env.python})",
            "",
            *(f"  {c.status:<5} {c.name:<{w}}  {c.detail}" for c in checks),
            "",
            f"Set-up on {_os_name(env)}:",
            *(f"  {line}" for line in setup_lines(env)),
            "",
            f"Required checks failed: {', '.join(bad)}." if bad else "All required checks passed.",
        ]
    )


def report_json(env: Environment, checks: list[Check]) -> dict[str, Any]:
    return {
        "ok": not failed(checks),
        "environment": asdict(env),
        "checks": [asdict(c) for c in checks],
        "setup": setup_lines(env),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    env = probe()
    checks = evaluate(env)
    print(json.dumps(report_json(env, checks), indent=2) if args.json else report_text(env, checks))
    return 1 if failed(checks) else 0


if __name__ == "__main__":
    sys.exit(main())
