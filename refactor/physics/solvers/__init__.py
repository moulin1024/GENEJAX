"""Numerical solver facades used by the math-first physics layer."""

from .linear_fields import (
    solve_ampere,
    solve_linear_field_system,
    solve_ohms_law,
    solve_quasineutrality,
)

__all__ = [
    "solve_ampere",
    "solve_linear_field_system",
    "solve_ohms_law",
    "solve_quasineutrality",
]
