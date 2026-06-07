"""JAX-first runtime data structures."""

from __future__ import annotations

from typing import Any, NamedTuple


class JaxState(NamedTuple):
    """Hot-path runtime state with stacked plane/species axes.

    Shapes:
    - fields: ``(n_phi, n_mesh)`` or structured tiles ``(n_phi, n_i, n_j)``
    - distribution ``f``: ``(n_phi, n_sp, n_mesh, n_vp, n_mu)`` or
      structured tiles ``(n_phi, n_sp, n_i, n_j, n_vp, n_mu)``
    """

    time: Any
    step_index: Any
    phi: Any
    apar: Any
    bpar: Any
    f: Any


class JaxFieldInputs(NamedTuple):
    """Field-equation input buffers on the JAX hot path."""

    co_qn: Any
    b_qn: Any
    b_amps_law: Any
    b_bpar: Any


class JaxSolveDiagnostics(NamedTuple):
    """Fixed-shape solver diagnostics suitable for JAX scans."""

    max_residual_norm: Any
    max_relative_residual: Any
    iterations: Any


class JaxStageDiagnostics(NamedTuple):
    """Fixed-shape RK4 stage diagnostics on the JAX hot path."""

    rhs_max_abs: Any
    field_solve: JaxSolveDiagnostics
    ohms_law: JaxSolveDiagnostics


class JaxStepDiagnostics(NamedTuple):
    """Fixed-shape one-step diagnostics on the JAX hot path."""

    dt: Any
    rhs_max_abs: Any
    stages: JaxStageDiagnostics
    final_field_solve: JaxSolveDiagnostics


class JaxRuntimeConfig(NamedTuple):
    """Static runtime switches for the JAX hot path."""

    dt: Any
    with_bpar: bool
    coll_type: str
    coll_type_id: int
    initial_perturbation: str
    noise_level: float
    noise_seed: int
    use_canonical_maxw: bool
    equilibrium_type: int


class JaxMomentProducts(NamedTuple):
    """Canonical kinetic moments on the JAX hot path."""

    density: Any
    parallel_flow: Any
    energy: Any
    charge_density: Any


class JaxStaticContext(NamedTuple):
    """JAX-side static data used by array-in/array-out kernels."""

    n_phi: int
    species_names: tuple[str, ...]
    arrays: dict[str, Any]
    prefactors: dict[str, Any]
    static_arrays: dict[str, Any]
    static_prefactors: dict[str, Any]
    static_species_params: Any
    static_toroidal_kernel: Any
    static_toroidal_kernel_with_vp_terms: Any
    static_toroidal_center_kernel: Any
    static_toroidal_center_kernel_with_vp_terms: Any
    collision_arrays: dict[str, Any]
    collision_params: dict[str, Any]
    collision_kernel: Any
    field_inputs_kernel: Any
    field_input_arrays: dict[str, Any]
    field_solver_arrays: dict[str, Any]
    initialization_arrays: dict[str, Any]
    ohms_arrays: dict[str, Any]
    ohms_kernel: Any
    config: JaxRuntimeConfig


class JaxSolverState(NamedTuple):
    """Solver configuration for the JAX runtime stage."""

    field_solver: str
    ohms_law_backend: str
    iterative_tol: float
    iterative_atol: float
    iterative_maxiter: int
    gmg_preconditioner_precision: str
    field_solve_distribution: str = "owner_broadcast"
    cached_collog: Any = None
