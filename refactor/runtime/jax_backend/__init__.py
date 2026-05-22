"""JAX-first runtime backend."""

from .adapters import (
    build_jax_static_context,
    configure_jax,
    from_jax_state,
    initialize_jax_state,
    replace_jax_fields,
    to_jax_state,
)
from .initialization import build_initial_distribution_jax
from .integrator import make_solver_state, rk4_step_jax, run_steps_jax, solve_fields_for_state_jax, step_jax_first
from .field_assembly import assemble_field_system_jax, field_matvec_jax, solve_assembled_jax_direct
from .moments import charge_density_jax, moments_jax
from .operators import (
    collision_moments_jax,
    collision_rhs_jax,
    coulomb_logarithm_jax,
    dynamic_rhs_jax,
    field_inputs_jax,
    ohms_inputs_jax,
    static_rhs_jax,
)
from .types import JaxFieldInputs, JaxMomentProducts, JaxSolverState, JaxState, JaxStaticContext

__all__ = [
    "JaxFieldInputs",
    "JaxMomentProducts",
    "JaxSolverState",
    "JaxState",
    "JaxStaticContext",
    "build_jax_static_context",
    "build_initial_distribution_jax",
    "assemble_field_system_jax",
    "charge_density_jax",
    "collision_moments_jax",
    "collision_rhs_jax",
    "configure_jax",
    "coulomb_logarithm_jax",
    "dynamic_rhs_jax",
    "field_inputs_jax",
    "field_matvec_jax",
    "from_jax_state",
    "initialize_jax_state",
    "make_solver_state",
    "moments_jax",
    "ohms_inputs_jax",
    "replace_jax_fields",
    "rk4_step_jax",
    "run_steps_jax",
    "solve_assembled_jax_direct",
    "solve_fields_for_state_jax",
    "static_rhs_jax",
    "step_jax_first",
    "to_jax_state",
]
