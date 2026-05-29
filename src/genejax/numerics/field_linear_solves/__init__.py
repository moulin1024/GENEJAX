"""Functional field-equation refactor package."""

from .assembly import (
    build_ampere_system_batch,
    build_ohms_law_system_batch,
    build_quasineutrality_system_batch,
    compute_quasineutrality_coefficients,
    solve_b_parallel,
)
from .cpu_executor import (
    CpuSolveConfig,
    build_amg_preconditioner,
    solve_csr_pyamg_fgmres,
    solve_system_batch_cpu,
)
from .csr_assembly import (
    BND_TYPE_DIRICHLET_IMMERSED,
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    build_field_equation_system,
    compute_boundary_row_data,
    compute_field_equation_stencil,
)
from .equilibrium_adapter import (
    build_field_equation_mesh_from_arrays,
    equilibrium_mesh_as_field_mesh,
    load_equilibrium_domain_as_field_mesh,
)
from .gpu_executor import GpuSolveConfig, solve_csr_amgx, solve_system_batch_gpu
from .mesh import build_field_mesh_state
from .types import (
    BoundaryRowData,
    CsrLinearSystem,
    FieldEquationInputs,
    FieldEquationMesh,
    FieldMeshState,
    LegacyConfigSnapshot,
    LegacyContextSnapshot,
    LegacyFieldEquationSnapshot,
    LegacyMeshSnapshot,
    LegacyNormalizationSnapshot,
    LegacySpeciesSnapshot,
    LegacyStaticRhsSnapshot,
    LinearSolveResult,
    PlaneSolveBatch,
    PlaneSystemBatch,
    QuasineutralityMoments,
)

_DRIVER_EXPORTS = {
    "attach_quadrature_to_field_mesh",
    "build_ampere_batch_from_snapshot",
    "build_ampere_batch_from_state",
    "build_ampere_rhs_from_distribution",
    "build_ampere_rhs_from_snapshot",
    "build_field_equation_inputs",
    "build_field_equation_inputs_from_snapshot",
    "build_field_mesh_from_snapshot",
    "build_legacy_config_snapshot",
    "build_legacy_context_snapshot",
    "build_legacy_field_equation_snapshot",
    "build_legacy_mesh_snapshot",
    "build_legacy_species_snapshot",
    "build_ohms_law_batch_from_coefficients",
    "build_ohms_law_batch_from_snapshot",
    "build_quasineutrality_batch_from_snapshot",
    "build_quasineutrality_batch_from_state",
    "build_quasineutrality_moments",
    "build_quasineutrality_moments_from_snapshot",
    "build_velocity_quadrature_weights",
}


def __getattr__(name: str):
    if name in _DRIVER_EXPORTS:
        from . import driver

        value = getattr(driver, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BND_TYPE_DIRICHLET_IMMERSED",
    "BND_TYPE_DIRICHLET_ZERO",
    "BND_TYPE_NEUMANN",
    "BoundaryRowData",
    "CpuSolveConfig",
    "CsrLinearSystem",
    "FieldEquationInputs",
    "FieldEquationMesh",
    "FieldMeshState",
    "GpuSolveConfig",
    "LegacyConfigSnapshot",
    "LegacyContextSnapshot",
    "LegacyFieldEquationSnapshot",
    "LegacyMeshSnapshot",
    "LegacyNormalizationSnapshot",
    "LegacySpeciesSnapshot",
    "LegacyStaticRhsSnapshot",
    "LinearSolveResult",
    "PlaneSolveBatch",
    "PlaneSystemBatch",
    "QuasineutralityMoments",
    "attach_quadrature_to_field_mesh",
    "build_amg_preconditioner",
    "build_ampere_batch_from_snapshot",
    "build_ampere_batch_from_state",
    "build_ampere_rhs_from_distribution",
    "build_ampere_rhs_from_snapshot",
    "build_ampere_system_batch",
    "build_field_equation_inputs",
    "build_field_equation_inputs_from_snapshot",
    "build_field_equation_mesh_from_arrays",
    "build_field_equation_system",
    "build_field_mesh_from_snapshot",
    "build_field_mesh_state",
    "build_legacy_config_snapshot",
    "build_legacy_context_snapshot",
    "build_legacy_field_equation_snapshot",
    "build_legacy_mesh_snapshot",
    "build_legacy_species_snapshot",
    "build_ohms_law_batch_from_coefficients",
    "build_ohms_law_batch_from_snapshot",
    "build_ohms_law_system_batch",
    "build_quasineutrality_batch_from_snapshot",
    "build_quasineutrality_batch_from_state",
    "build_quasineutrality_moments",
    "build_quasineutrality_moments_from_snapshot",
    "build_quasineutrality_system_batch",
    "build_velocity_quadrature_weights",
    "compute_boundary_row_data",
    "compute_field_equation_stencil",
    "compute_quasineutrality_coefficients",
    "equilibrium_mesh_as_field_mesh",
    "load_equilibrium_domain_as_field_mesh",
    "solve_b_parallel",
    "solve_csr_amgx",
    "solve_csr_pyamg_fgmres",
    "solve_system_batch_cpu",
    "solve_system_batch_gpu",
]
