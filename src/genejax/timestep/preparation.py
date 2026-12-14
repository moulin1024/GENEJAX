"""Prepare field execution adapters for a runtime-owned resource bundle."""

from genejax.field_solver.ohm import build_jitted_ohm_input_runner
from genejax.field_solver.runtime import field_solver_for_model
from genejax.field_solver.stage import (
    build_jitted_gmg_field_stage_runner,
    build_jitted_gmg_ohm_solve_runner,
)
from genejax.runtime.resources import SolverResources
from genejax.timestep.shared_kernels import build_induction_rhs_kernel, build_maxwell_input_kernel


def prepare_solver_resources(model) -> SolverResources:
    policy = model.policies.get("field")
    if policy is None:
        return SolverResources()
    solver = str(policy["solver"])
    if solver == "hypre":
        from genejax.backend.jax.hypre_field import (
            build_jitted_hypre_field_stage_runner,
            build_jitted_hypre_ohm_solve_runner,
        )
        from genejax.model.policies import resolve_execution_policies

        hypre_policy = resolve_execution_policies(model=model).hypre
        return SolverResources(
            field_solver=build_jitted_hypre_field_stage_runner(
                model.field_static, model.field_caches, policy["policy"],
                hypre_policy=hypre_policy,
            ),
            ohm_solver=build_jitted_hypre_ohm_solve_runner(
                model.field_static, model.field_caches, policy["policy"],
                hypre_policy=hypre_policy,
            ),
            ohm_input_runner=build_jitted_ohm_input_runner(model.ohm_arrays),
            maxwell_input_kernel=build_maxwell_input_kernel(model.field_inputs_static),
            induction_rhs_kernel=build_induction_rhs_kernel(
                model.kinetic_static_arrays["induction"], model.plans["induction"],
            ),
        )
    if solver != "gmg":
        return SolverResources(field_solver=field_solver_for_model(model))
    return SolverResources(
        field_solver=build_jitted_gmg_field_stage_runner(
            model.field_static, model.field_caches, policy["policy"]
        ),
        ohm_solver=build_jitted_gmg_ohm_solve_runner(
            model.field_static, model.field_caches, policy["policy"]
        ),
        ohm_input_runner=build_jitted_ohm_input_runner(model.ohm_arrays),
        maxwell_input_kernel=build_maxwell_input_kernel(model.field_inputs_static),
        induction_rhs_kernel=build_induction_rhs_kernel(
            model.kinetic_static_arrays["induction"], model.plans["induction"],
        ),
    )
