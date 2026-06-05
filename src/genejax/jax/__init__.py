"""JAX backend hot path."""

from importlib import import_module

_EXPORTS = {
    "JaxFieldInputs": ".types",
    "JaxMomentProducts": ".types",
    "JaxRuntimeConfig": ".types",
    "JaxSolveDiagnostics": ".types",
    "JaxDistributedConfig": ".distributed",
    "JaxSolverState": ".types",
    "JaxStageDiagnostics": ".types",
    "JaxState": ".types",
    "JaxStepDiagnostics": ".types",
    "JaxStaticContext": ".types",
    "PHI_STATIC_RHS_HALO_WIDTH": ".phi_sharding",
    "PhiShardRange": ".phi_sharding",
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
    "addressable_phi_shards": ".distributed",
    "device_put_phi_sharded_state": ".distributed",
    "field_inputs": ".operators",
    "field_matvec": ".field_assembly",
    "initialize_jax_distributed_from_environment": ".distributed",
    "make_phi_mesh": ".distributed",
    "make_solver_state": ".integrator",
    "make_stage_fused_phi_sharded_runner": ".integrator",
    "moments": ".moments",
    "ohms_inputs": ".operators",
    "partition_phi": ".phi_sharding",
    "phi_window_indices": ".phi_sharding",
    "phi_runtime_shardings": ".distributed",
    "process_summary": ".distributed",
    "replace_jax_fields": ".integrator",
    "rk4_step": ".integrator",
    "rk4_step_phi_sharded_spmd": ".integrator",
    "run_production": ".integrator",
    "run_steps": ".integrator",
    "restrict_field_co_levels": ".field_assembly",
    "restrict_field_inner_levels": ".field_assembly",
    "solve_assembled_direct": ".field_assembly",
    "solve_assembled_direct_arrays": ".field_assembly",
    "solve_fields_for_state": ".integrator",
    "solve_fields_for_state_phi_sharded_spmd": ".integrator",
    "shutdown_jax_distributed": ".distributed",
    "static_rhs": ".operators",
    "static_rhs_phi_shard": ".operators",
    "static_rhs_phi_sharded_simulated": ".operators",
    "static_rhs_phi_sharded_spmd": ".operators",
    "static_rhs_phi_window": ".operators",
    "static_rhs_structured_packed": ".operators",
    "validate_phi_sharding_ready": ".distributed",
    "validate_runtime_sharding_ready": ".distributed",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
