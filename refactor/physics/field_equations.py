"""Field-equation requests and lowered linear-system representations."""

from __future__ import annotations

from typing import Any, NamedTuple


class FieldEquationRequest(NamedTuple):
    """Mathematical description of one discrete field equation.

    The request intentionally sits above any particular linear solver.  CSR
    solvers and matrix-free solvers can lower this same equation description to
    their own preferred representation.
    """

    equation: str
    unknown: str
    coefficient: Any
    xi: Any
    lambda_: Any
    source: Any
    boundary_rhs: Any = None
    ghost_rhs: Any = None


class MaxwellFieldEquationRequests(NamedTuple):
    """Quasineutrality and Ampere requests for one toroidal plane."""

    quasineutrality: FieldEquationRequest
    ampere: FieldEquationRequest


class CsrFieldSystem(NamedTuple):
    """CSR data and RHS for one field equation."""

    data: Any
    rhs: Any


class MatrixFreeFieldSystem(NamedTuple):
    """Matrix-free operator data and RHS for one field equation."""

    coeffs: Any
    rhs: Any
    diag: Any
    level_operators: Any | None = None


class FieldSolverPolicy(NamedTuple):
    """Numerical policy for lowering and solving a field equation."""

    kind: str = "jax_direct"
    tol: float = 1.0e-10
    atol: float = 1.0e-12
    maxiter: int = 15
