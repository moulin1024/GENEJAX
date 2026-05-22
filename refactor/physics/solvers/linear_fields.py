"""Linear solver boundary for discrete field equations."""

from __future__ import annotations

from typing import Any

from refactor.execution.jax.field_assembly import (
    assemble_field_operator_hierarchy_jax,
    assemble_field_operator_jax,
    assemble_field_system_jax,
    solve_assembled_jax_direct,
)
from refactor.execution.jax.types import JaxStaticContext
from refactor.numerics.gmg_linear_solves import solve_field_operator_jax_gmg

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
) -> tuple[Any, dict[str, Any]]:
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
    data, rhs = assemble_field_system_jax(
        field_equation.coefficient,
        field_equation.xi,
        field_equation.lambda_,
        field_equation.source,
        static,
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
        coeffs, rhs, diag, levels = assemble_field_operator_hierarchy_jax(
            field_equation.coefficient,
            field_equation.xi,
            field_equation.lambda_,
            field_equation.source,
            static,
        )
        return MatrixFreeFieldSystem(coeffs=coeffs, rhs=rhs, diag=diag, level_operators=levels)
    coeffs, rhs, diag = assemble_field_operator_jax(
        field_equation.coefficient,
        field_equation.xi,
        field_equation.lambda_,
        field_equation.source,
        static,
    )
    return MatrixFreeFieldSystem(coeffs=coeffs, rhs=rhs, diag=diag, level_operators=None)


def solve_csr_direct_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
) -> tuple[Any, dict[str, Any]]:
    """Solve one field equation through the CSR direct sparse surrogate."""

    csr = assemble_csr_field_system(field_equation, system)
    return solve_assembled_jax_direct(
        csr.data,
        csr.rhs,
        execution_static(system),
        equation=field_equation.equation,
    )


def solve_matrix_free_gmg_field_system(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy,
) -> tuple[Any, dict[str, Any]]:
    """Solve one field equation through the matrix-free GMG policy."""

    static = execution_static(system)
    matrix_free = assemble_matrix_free_field_system(field_equation, static, with_hierarchy=True)
    solution, diagnostics = solve_field_operator_jax_gmg(
        matrix_free.coeffs,
        matrix_free.rhs,
        matrix_free.diag,
        static,
        level_operators=matrix_free.level_operators,
        tol=policy.tol,
        atol=policy.atol,
        maxiter=policy.maxiter,
    )
    return solution, {
        "solver": policy.kind,
        "tol": policy.tol,
        "atol": policy.atol,
        "maxiter": policy.maxiter,
        "residual_norm": diagnostics["max_residual_norm"],
        "relative_residual": diagnostics["max_relative_residual"],
        "matrix_n": int(static.field_solver_arrays["n_points"]),
        "equation": field_equation.equation,
        "unknown": field_equation.unknown,
        "assembly": "matrix_free_jax",
    }


def solve_quasineutrality(
    field_equation: FieldEquationRequest,
    system: SystemLike,
    *,
    policy: FieldSolverPolicy | str | None = None,
) -> tuple[Any, dict[str, Any]]:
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
) -> tuple[Any, dict[str, Any]]:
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
) -> tuple[Any, dict[str, Any]]:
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
