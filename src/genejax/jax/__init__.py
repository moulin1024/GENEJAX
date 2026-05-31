"""JAX backend hot path."""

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
    "build_initial_distribution": ".initialization",
    "assemble_field_operator_hierarchy_from_components": ".field_assembly",
    "assemble_field_rhs": ".field_assembly",
    "assemble_field_system": ".field_assembly",
    "assemble_field_operator_hierarchy": ".field_assembly",
    "assemble_field_operator": ".field_assembly",
    "charge_density": ".moments",
    "collision_moments": ".operators",
    "collision_rhs": ".operators",
    "coulomb_logarithm": ".operators",
    "compile_production_runner": ".integrator",
    "dynamic_rhs": ".operators",
    "field_inputs": ".operators",
    "field_matvec": ".field_assembly",
    "make_solver_state": ".integrator",
    "moments": ".moments",
    "ohms_inputs": ".operators",
    "replace_jax_fields": ".integrator",
    "rk4_step": ".integrator",
    "run_production": ".integrator",
    "run_steps": ".integrator",
    "restrict_field_co_levels": ".field_assembly",
    "restrict_field_inner_levels": ".field_assembly",
    "solve_assembled_direct": ".field_assembly",
    "solve_assembled_direct_arrays": ".field_assembly",
    "solve_fields_for_state": ".integrator",
    "static_rhs": ".operators",
    "static_rhs_structured_packed": ".operators",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
