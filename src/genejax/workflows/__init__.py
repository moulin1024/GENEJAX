"""User-facing workflow facade.

The facade is intentionally lazy. Console entry points import this package
before their ``main()`` functions can configure JAX/CUDA allocator settings.
Eagerly importing JAX-backed workflow modules here can therefore lock in the
wrong GPU allocator before commands such as ``genejax.profile`` run.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "read_namelist_subset": "genejax.io.params",
    "read_run_config": "genejax.io.params",
    "build_static_context_from_ref": "genejax.workflows.context",
    "initialize_empty_state": "genejax.workflows.context",
    "read_restart_h5": "genejax.io.restart",
    "write_restart_h5": "genejax.io.restart",
    "apply_quasineutrality_correction": "genejax.workflows.initial_conditions",
    "build_initial_distribution": "genejax.workflows.initial_conditions",
    "build_initial_distribution_cupy": "genejax.workflows.initial_conditions",
    "build_initial_distribution_host": "genejax.workflows.initial_conditions",
    "build_initial_species_states": "genejax.workflows.initial_conditions",
    "canonical_rho_for_species": "genejax.workflows.initial_conditions",
    "maxwellian_distribution": "genejax.workflows.initial_conditions",
    "profile_values": "genejax.workflows.initial_conditions",
    "sine_profile_values": "genejax.workflows.initial_conditions",
    "velocity_area_weights_for_species": "genejax.workflows.initial_conditions",
    "with_initial_distribution": "genejax.workflows.initial_conditions",
    "compute_moments": "genejax.workflows.moments",
    "velocity_weight_2d": "genejax.workflows.moments",
    "initialize_simulation": "genejax.workflows.runtime_pipeline",
    "rhs": "genejax.workflows.runtime_pipeline",
    "rk4_step": "genejax.workflows.runtime_pipeline",
    "step": "genejax.workflows.runtime_pipeline",
    "exchange_toroidal_state": "genejax.io.layout",
    "slice_context_phi": "genejax.io.layout",
    "slice_state_phi": "genejax.io.layout",
    "stack_plane_states": "genejax.io.layout",
    "CollisionConfig": "genejax.io.state",
    "FieldEquationInputs": "genejax.io.state",
    "FieldState": "genejax.io.state",
    "GyrokineticSystemConfig": "genejax.io.state",
    "InitialConditionConfig": "genejax.io.state",
    "MeshConfig": "genejax.io.state",
    "MomentProducts": "genejax.io.state",
    "NormalizationConfig": "genejax.io.state",
    "NumericalEquilibriumConfig": "genejax.io.state",
    "ProfileConfig": "genejax.io.state",
    "RunConfig": "genejax.io.state",
    "SimulationState": "genejax.io.state",
    "SpeciesConfig": "genejax.io.state",
    "SpeciesState": "genejax.io.state",
    "StaticContext": "genejax.io.state",
    "StateDerivative": "genejax.io.state",
    "SineProfileConfig": "genejax.io.state",
    "TimeLoopConfig": "genejax.io.state",
    "VelocityGrid": "genejax.io.state",
    "JaxFieldInputs": "genejax.jax",
    "JaxRuntimeConfig": "genejax.jax",
    "JaxSolveDiagnostics": "genejax.jax",
    "JaxDistributedConfig": "genejax.jax",
    "JaxSolverState": "genejax.jax",
    "JaxStageDiagnostics": "genejax.jax",
    "JaxState": "genejax.jax",
    "JaxStepDiagnostics": "genejax.jax",
    "JaxStaticContext": "genejax.jax",
    "PHI_STATIC_RHS_HALO_WIDTH": "genejax.jax",
    "PhiShardRange": "genejax.jax",
    "collision_rhs": "genejax.jax",
    "dynamic_rhs": "genejax.jax",
    "addressable_phi_shards": "genejax.jax",
    "device_put_phi_sharded_state": "genejax.jax",
    "field_inputs": "genejax.jax",
    "initialize_jax_distributed_from_environment": "genejax.jax",
    "make_phi_mesh": "genejax.jax",
    "make_solver_state": "genejax.jax",
    "ohms_inputs": "genejax.jax",
    "partition_phi": "genejax.jax",
    "phi_window_indices": "genejax.jax",
    "phi_runtime_shardings": "genejax.jax",
    "process_summary": "genejax.jax",
    "run_production": "genejax.jax",
    "run_steps": "genejax.jax",
    "solve_assembled_direct": "genejax.jax",
    "solve_assembled_direct_arrays": "genejax.jax",
    "solve_fields_for_state": "genejax.jax",
    "shutdown_jax_distributed": "genejax.jax",
    "static_rhs": "genejax.jax",
    "static_rhs_phi_shard": "genejax.jax",
    "static_rhs_phi_sharded_simulated": "genejax.jax",
    "static_rhs_phi_sharded_spmd": "genejax.jax",
    "static_rhs_phi_window": "genejax.jax",
    "validate_phi_sharding_ready": "genejax.jax",
    "build_jax_static_context": "genejax.workflows.jax_runtime",
    "from_jax_state": "genejax.workflows.jax_runtime",
    "initialize_jax_state": "genejax.workflows.jax_runtime",
    "replace_jax_fields": "genejax.workflows.jax_runtime",
    "scan_diagnostics_to_dict_list": "genejax.workflows.jax_runtime",
    "solve_diagnostics_to_dict": "genejax.workflows.jax_runtime",
    "step_diagnostics_to_dict": "genejax.workflows.jax_runtime",
    "step_jax_first": "genejax.workflows.jax_runtime",
    "to_jax_state": "genejax.workflows.jax_runtime",
    "build_velocity_grid": "genejax.numerics.velocity_grid",
    "gauss_laguerre_grid": "genejax.numerics.velocity_grid",
    "midpoint_weights": "genejax.numerics.velocity_grid",
    "simpson_weights": "genejax.numerics.velocity_grid",
    "staggered_linspace": "genejax.numerics.velocity_grid",
    "trapezoidal_weights": "genejax.numerics.velocity_grid",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
