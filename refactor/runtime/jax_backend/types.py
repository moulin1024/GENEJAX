"""JAX-first runtime data structures."""

from __future__ import annotations

from typing import Any, NamedTuple


class JaxState(NamedTuple):
    """Hot-path runtime state with stacked plane/species axes.

    Shapes:
    - fields: ``(n_phi, n_mesh)``
    - distribution ``f``: ``(n_phi, n_sp, n_mesh, n_vp, n_mu)``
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
    static_kernel: Any
    static_kernel_with_vp_terms: Any
    collision_arrays: dict[str, Any]
    collision_params: dict[str, Any]
    collision_kernel: Any
    field_inputs_kernel: Any
    field_input_arrays: dict[str, Any]
    field_solver_arrays: dict[str, Any]
    initialization_arrays: dict[str, Any]
    ohms_arrays: dict[str, Any]
    ohms_kernel: Any
    config: dict[str, Any]


class JaxSolverState(NamedTuple):
    """Host bridge solver configuration for the first JAX-first runtime stage."""

    host_context: Any
    field_solver: str
    ohms_law_backend: str
