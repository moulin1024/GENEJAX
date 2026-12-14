"""Prepare field execution adapters for a runtime-owned resource bundle."""

from genejax.field_solver.ohm import build_jitted_ohm_input_runner
from genejax.field_solver.runtime import field_solver_for_model
from genejax.field_solver.stage import get_field_solver_backend
from genejax.runtime.resources import SolverResources
from genejax.timestep.shared_kernels import build_induction_rhs_kernel, build_maxwell_input_kernel


def prepare_solver_resources(model) -> SolverResources:
    policy = model.policies.get("field")
    if policy is None:
        return SolverResources()
    solver = str(policy["solver"])
    if solver == "hypre":
        backend = get_field_solver_backend()
        return SolverResources(
            field_solver=backend.build_model_maxwell_runner(model),
            ohm_solver=backend.build_model_ohm_runner(model),
            ohm_input_runner=build_jitted_ohm_input_runner(model.ohm_arrays),
            maxwell_input_kernel=build_maxwell_input_kernel(model.field_inputs_static),
            induction_rhs_kernel=build_induction_rhs_kernel(
                model.kinetic_static_arrays["induction"],
                model.plans["induction"],
            ),
        )
    return SolverResources(field_solver=field_solver_for_model(model))
