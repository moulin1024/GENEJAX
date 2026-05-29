"""Numerical solver facades used by the math-first physics layer."""

from genejax.numerics.fields import (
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
    "assemble_csr_field_system",
    "assemble_matrix_free_field_system",
    "solve_ampere",
    "solve_csr_direct_field_system",
    "solve_linear_field_system",
    "solve_matrix_free_gmg_field_system",
    "solve_ohms_law",
    "solve_quasineutrality",
]
