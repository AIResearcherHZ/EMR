"""The ``decoupled`` HOI baseline (moved to ``tasks/hoi/pipeline.py``; this module keeps the former import path)."""

from emr.tasks.hoi.pipeline import DEC_DEFAULTS as DEFAULTS
from emr.tasks.hoi.pipeline import DecoupledMethod

__all__ = ["DEFAULTS", "DecoupledMethod"]
