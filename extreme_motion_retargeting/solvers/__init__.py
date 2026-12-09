"""Shared solver infrastructure (frax / JAX)."""

from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64, set_cpu_device_count

__all__ = ["configure_jax_env", "enable_x64", "set_cpu_device_count"]
