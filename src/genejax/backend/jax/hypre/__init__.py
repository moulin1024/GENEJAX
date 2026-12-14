"""Distributed HYPRE XLA FFI field-solver backend (CUDA + CPU host fallback)."""

from __future__ import annotations

from genejax.backend.jax.hypre.loader import discover_hypre_and_mpi, ensure_loaded, hypre_available
from genejax.backend.jax.hypre.runners import (
    build_jitted_hypre_field_stage_runner,
    build_jitted_hypre_ohm_solve_runner,
    get_hypre_backend,
    solve_field_operator_hypre,
)
from genejax.backend.jax.hypre.rz_owner import HypreRZFieldOwner

__all__ = [
    "HypreRZFieldOwner",
    "build_jitted_hypre_field_stage_runner",
    "build_jitted_hypre_ohm_solve_runner",
    "discover_hypre_and_mpi",
    "ensure_loaded",
    "get_hypre_backend",
    "hypre_available",
    "solve_field_operator_hypre",
]
