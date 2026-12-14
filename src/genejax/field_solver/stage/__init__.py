"""Stage-level orchestration for field solves."""

from genejax.field_solver.placement import FieldSolverPlacement
from genejax.field_solver.stage.direct import solve_field_stage_direct
from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.field_solver.stage.solve import (
    register_field_solver_backend,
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
    "FieldSolverPlacement",
    "register_field_solver_backend",
    "solve_field_operator",
    "solve_field_stage",
    "solve_field_stage_direct",
    "solve_maxwell_fields",
    "solve_ohm_field",
]
