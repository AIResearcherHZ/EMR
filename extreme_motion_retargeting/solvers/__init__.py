"""Shared solver infrastructure (frax / JAX).

Every retargeting optimization of EMR runs on frax (JAX kinematics) with ElastiQP for the QPs.
This package is the place for what the task solvers share:

* :mod:`~extreme_motion_retargeting.solvers.jax_setup`: the JAX process configuration (CPU,
  float64, thread count, number of CPU devices), applied before JAX is first imported.
* :mod:`~extreme_motion_retargeting.solvers.block_programs`: compiled JAX programs that work on
  blocks of a fixed number of rows (frames), so one compiled program serves every clip length
  (``RowProgram``, ``MapProgram``, ``ScanProgram``, ``ProgramCache``).

Shared SQP / ElastiQP building blocks (trust-region loop, QP assembly, merit functions) move here
when a second task solver needs them; today they live in
:mod:`extreme_motion_retargeting.tasks.dexterous.solver`. Importing this package does not import
JAX.
"""

from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64, set_cpu_device_count

__all__ = ["configure_jax_env", "enable_x64", "set_cpu_device_count"]
