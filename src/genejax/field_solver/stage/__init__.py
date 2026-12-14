"""Field-solve stage contracts and orchestration."""

from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.direct import (
    solve_field_requests_direct,
    solve_field_stage_direct,
)
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.field_solver.stage.solve import (
    FieldSolverBackend,
    get_field_solver_backend,
    register_field_solver_backend,
    register_field_solver_backend_loader,
    solve_field_operator,
    solve_field_stage,
    solve_maxwell_fields,
    solve_ohm_field,
)
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldInitialGuess,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)

__all__ = [
    "EquationSolveDiagnostics",
    "FieldInitialGuess",
    "FieldSolveDiagnostics",
    "FieldSolveOutputs",
    "FieldSolvePolicy",
    "FieldSolverBackend",
    "FieldSolverPlacement",
    "get_field_solver_backend",
    "register_field_solver_backend",
    "register_field_solver_backend_loader",
    "solve_field_operator",
    "solve_field_requests_direct",
    "solve_field_stage",
    "solve_field_stage_direct",
    "solve_maxwell_fields",
    "solve_ohm_field",
]
