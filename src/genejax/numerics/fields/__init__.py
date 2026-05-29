"""Field-system assembly and solver facades."""

from __future__ import annotations

from .linear import (
    SystemLike,
    assemble_csr_field_system,
    assemble_matrix_free_field_system,
    solve_ampere,
    solve_csr_direct_field_system,
    solve_linear_field_system,
    solve_matrix_free_gmg_field_system,
    solve_ohms_law,
    solve_quasineutrality,
)

__all__ = [
    "SystemLike",
    "assemble_csr_field_system",
    "assemble_matrix_free_field_system",
    "solve_ampere",
    "solve_csr_direct_field_system",
    "solve_linear_field_system",
    "solve_matrix_free_gmg_field_system",
    "solve_ohms_law",
    "solve_quasineutrality",
]
