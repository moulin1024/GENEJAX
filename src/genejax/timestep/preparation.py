"""Prepare field execution adapters for a runtime-owned resource bundle."""

from genejax.field_solver.runtime import field_solver_for_model
from genejax.field_solver.stage import get_field_solver_backend
from genejax.runtime.resources import SolverResources


def prepare_solver_resources(model) -> SolverResources:
    """Build run-owned Maxwell and Ohm field-solver callables from ``model.policies['field']``."""
    policy = model.policies.get("field")
    if policy is None:
        return SolverResources()
    solver = str(policy["solver"])
    if solver == "hypre":
        backend = get_field_solver_backend()
        return SolverResources(
            field_solver=backend.build_model_maxwell_runner(model),
            ohm_solver=backend.build_model_ohm_runner(model),
        )
    return SolverResources(field_solver=field_solver_for_model(model))
