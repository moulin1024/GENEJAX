"""Divertor-region partitioning helpers."""

from .subdivision import gradual_step_breaks, width_guided_breaks_from_endpoint
from .topology import DivertorBreaks, build_divertor_breaks

__all__ = [
    "DivertorBreaks",
    "build_divertor_breaks",
    "gradual_step_breaks",
    "width_guided_breaks_from_endpoint",
]
