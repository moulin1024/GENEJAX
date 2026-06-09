"""Stage-level orchestration for field solves."""

from genejax_refactor.field_solver.stage.policies import GMGPolicy
from genejax_refactor.field_solver.stage.solve import (
    solve_field_stage,
    solve_maxwell_fields,
    solve_ohm_field,
)
from genejax_refactor.field_solver.stage.types import (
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
    "GMGPolicy",
    "solve_field_stage",
    "solve_maxwell_fields",
    "solve_ohm_field",
]

