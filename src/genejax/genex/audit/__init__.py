"""Audit helpers that compare GeneJAX artifacts with GENEX/PARALLAX references."""

from __future__ import annotations

from .checkpoints import (
    load_genex_checkpoint_distribution,
    load_genex_checkpoint_distribution_toroidal,
    load_genex_one_step_derivative,
)
from .fields import compute_field_equation_inputs, solve_fields_direct
from .mesh import parallax_mesh_audit, write_parallax_mesh_audit
from .stage import audit_genex_stage_dumps, load_genex_stage_dump
from .static_context import (
    audit_static_context_against_ref,
    compute_genex_mom_2d,
)

__all__ = [
    "audit_genex_stage_dumps",
    "audit_static_context_against_ref",
    "compute_field_equation_inputs",
    "compute_genex_mom_2d",
    "load_genex_checkpoint_distribution",
    "load_genex_checkpoint_distribution_toroidal",
    "load_genex_one_step_derivative",
    "load_genex_stage_dump",
    "parallax_mesh_audit",
    "solve_fields_direct",
    "write_parallax_mesh_audit",
]
