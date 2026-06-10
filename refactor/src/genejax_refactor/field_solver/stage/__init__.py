"""Stage-level orchestration for field solves."""

from genejax_refactor.field_solver.placement import FieldSolverPlacement
from genejax_refactor.field_solver.stage.direct import solve_field_stage_direct
from genejax_refactor.field_solver.stage.jit_runner import (
    build_jitted_gmg_field_stage_runner,
    build_jitted_gmg_ohm_solve_runner,
)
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
    "FieldSolverPlacement",
    "FieldInitialGuess",
    "FieldSolveDiagnostics",
    "FieldSolveOutputs",
    "GMGPolicy",
    "build_jitted_gmg_field_stage_runner",
    "build_jitted_gmg_ohm_solve_runner",
    "solve_field_stage_direct",
    "solve_field_stage",
    "solve_maxwell_fields",
    "solve_ohm_field",
]
