"""JAX execution hot path."""

from importlib import import_module

_EXPORTS = {
    "JaxFieldInputs": ".types",
    "JaxMomentProducts": ".types",
    "JaxRuntimeConfig": ".types",
    "JaxSolveDiagnostics": ".types",
    "JaxSolverState": ".types",
    "JaxStageDiagnostics": ".types",
    "JaxState": ".types",
    "JaxStepDiagnostics": ".types",
    "JaxStaticContext": ".types",
    "build_initial_distribution_jax": ".initialization",
    "assemble_field_system_jax": ".field_assembly",
    "assemble_field_operator_hierarchy_jax": ".field_assembly",
    "assemble_field_operator_jax": ".field_assembly",
    "charge_density_jax": ".moments",
    "collision_moments_jax": ".operators",
    "collision_rhs_jax": ".operators",
    "coulomb_logarithm_jax": ".operators",
    "dynamic_rhs_jax": ".operators",
    "field_inputs_jax": ".operators",
    "field_matvec_jax": ".field_assembly",
    "make_solver_state": ".integrator",
    "moments_jax": ".moments",
    "ohms_inputs_jax": ".operators",
    "replace_jax_fields": ".integrator",
    "rk4_step_jax": ".integrator",
    "rk4_step_jax_arrays": ".integrator",
    "run_production_jax": ".integrator",
    "run_steps_jax": ".integrator",
    "run_steps_jax_arrays": ".integrator",
    "solve_assembled_jax_direct": ".field_assembly",
    "solve_assembled_jax_direct_arrays": ".field_assembly",
    "solve_fields_for_state_jax": ".integrator",
    "static_rhs_jax": ".operators",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
