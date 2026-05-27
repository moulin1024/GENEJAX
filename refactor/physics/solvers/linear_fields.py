"""Linear solver boundary for discrete field equations."""

from __future__ import annotations

from typing import Any

from refactor.execution.jax.field_assembly import (
    assemble_field_operator_hierarchy,
    assemble_field_operator,
    assemble_field_system,
    solve_assembled_direct_arrays,
    solve_field_operator_gmg,
)
from refactor.execution.jax.types import JaxSolveDiagnostics, JaxStaticContext

from ..field_equations import (
    CsrFieldSystem,
    FieldEquationRequest,
    FieldSolverPolicy,
    MatrixFreeFieldSystem,
)
from ..system import GyrokineticSystem, execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def solve_linear_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy | str | None = None,
    equation: str | None = None,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve one field equation through the requested numerical policy.

    The physics layer passes a solver-independent field-equation request.  This
    boundary lowers that request to the representation required by the chosen
    solver backend.
    """

    request = _with_equation_override(field_equation, equation)
    solver_policy = _normalize_policy(policy)
    if solver_policy.kind in {"jax_direct", "csr_direct"}:
        return solve_csr_direct_field_system(request, system)
    if solver_policy.kind == "csr_amg":
        raise NotImplementedError("csr_amg policy is not wired into the physics facade yet")
    if solver_policy.kind in {"jax_gmg", "matrix_free_gmg"}:
        if int(execution_static(system).field_solver_arrays.get("gmg_n_levels", 1)) <= 1:
            return solve_csr_direct_field_system(request, system)
        return solve_matrix_free_gmg_field_system(request, system, policy=solver_policy)
    raise ValueError(f"unknown field solver policy: {solver_policy.kind!r}")


def assemble_csr_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
) -> CsrFieldSystem:
    """Lower one field-equation request to the fixed CSR representation."""

    static = execution_static(system)
    data, rhs = assemble_field_system(
        field_equation.coefficient,
        field_equation.xi,
        field_equation.lambda_,
        field_equation.source,
        static,
        boundary_rhs=field_equation.boundary_rhs,
        ghost_rhs=field_equation.ghost_rhs,
    )
    return CsrFieldSystem(data=data, rhs=rhs)


def assemble_matrix_free_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    with_hierarchy: bool = True,
) -> MatrixFreeFieldSystem:
    """Lower one field-equation request to matrix-free operator data."""

    static = execution_static(system)
    if with_hierarchy:
        coeffs, rhs, diag, levels = assemble_field_operator_hierarchy(
            field_equation.coefficient,
            field_equation.xi,
            field_equation.lambda_,
            field_equation.source,
            static,
            boundary_rhs=field_equation.boundary_rhs,
            ghost_rhs=field_equation.ghost_rhs,
        )
        return MatrixFreeFieldSystem(coeffs=coeffs, rhs=rhs, diag=diag, level_operators=levels)
    coeffs, rhs, diag = assemble_field_operator(
        field_equation.coefficient,
        field_equation.xi,
        field_equation.lambda_,
        field_equation.source,
        static,
        boundary_rhs=field_equation.boundary_rhs,
        ghost_rhs=field_equation.ghost_rhs,
    )
    return MatrixFreeFieldSystem(coeffs=coeffs, rhs=rhs, diag=diag, level_operators=None)


def solve_csr_direct_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve one field equation through the CSR direct sparse surrogate."""

    csr = assemble_csr_field_system(field_equation, system)
    return solve_assembled_direct_arrays(csr.data, csr.rhs, execution_static(system))


def solve_matrix_free_gmg_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve one field equation through the matrix-free GMG policy."""

    static = execution_static(system)
    matrix_free = assemble_matrix_free_field_system(field_equation, static, with_hierarchy=True)
    return solve_field_operator_gmg(
        matrix_free.coeffs,
        matrix_free.rhs,
        matrix_free.diag,
        static,
        level_operators=matrix_free.level_operators,
        tol=policy.tol,
        atol=policy.atol,
        maxiter=policy.maxiter,
    )


def solve_quasineutrality(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy | str | None = None,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve the quasineutrality equation for phi."""

    return solve_linear_field_system(
        field_equation,
        system,
        policy=policy,
        equation="quasineutrality",
    )


def solve_ampere(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy | str | None = None,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve the parallel Ampere equation for A_parallel."""

    return solve_linear_field_system(
        field_equation,
        system,
        policy=policy,
        equation="ampere",
    )


def solve_ohms_law(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy | str | None = None,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Solve the discrete Ohm-law equation for E_parallel."""

    return solve_linear_field_system(
        field_equation,
        system,
        policy=policy,
        equation="ohms_law",
    )


def _normalize_policy(policy: FieldSolverPolicy | str | None) -> FieldSolverPolicy:
    if policy is None:
        return FieldSolverPolicy()
    if isinstance(policy, str):
        return FieldSolverPolicy(kind=policy)
    return policy


def _with_equation_override(
    field_equation: FieldEquationRequest,
    equation: str | None,
) -> FieldEquationRequest:
    if equation is None or equation == field_equation.equation:
        return field_equation
    return field_equation._replace(equation=equation)
