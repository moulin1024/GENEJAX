"""Prepare field execution adapters for a runtime-owned resource bundle."""

from genejax.field_solver.ohm import build_jitted_ohm_input_runner
from genejax.field_solver.runtime import field_solver_for_model
from genejax.field_solver.stage import (
    build_jitted_gmg_field_stage_runner,
    build_jitted_gmg_ohm_solve_runner,
)
from genejax.runtime.resources import SolverResources


def prepare_solver_resources(model) -> SolverResources:
    policy = model.policies.get("field")
    if policy is None:
        return SolverResources()
    if policy["solver"] != "gmg":
        return SolverResources(field_solver=field_solver_for_model(model))
    return SolverResources(
        field_solver=build_jitted_gmg_field_stage_runner(
            model.field_static, model.field_caches, policy["policy"]
        ),
        ohm_solver=build_jitted_gmg_ohm_solve_runner(
            model.field_static, model.field_caches, policy["policy"]
        ),
        ohm_input_runner=build_jitted_ohm_input_runner(model.ohm_arrays),
    )
