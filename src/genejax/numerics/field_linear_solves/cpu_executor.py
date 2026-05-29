"""CPU executor for functional field-equation system batches."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
from scipy import sparse

from .csr_assembly import build_field_equation_system
from .types import (
    CsrLinearSystem,
    FieldMeshState,
    LinearSolveResult,
    PlaneSolveBatch,
    PlaneSystemBatch,
)


def _require_pyamg() -> Any:
    try:
        import pyamg
    except ImportError as exc:
        raise RuntimeError("The cpu-pyamg field solver requires pyamg to be installed.") from exc
    return pyamg


class CpuSolveConfig(tuple):
    """Immutable CPU solve config."""

    __slots__ = ()
    _fields = ("amg", "tol", "maxiter", "restart")

    def __new__(cls, amg="smoothed_aggregation", tol=1.0e-10, maxiter=200, restart=30):
        return tuple.__new__(cls, (str(amg), float(tol), int(maxiter), int(restart)))

    amg = property(lambda self: self[0])
    tol = property(lambda self: self[1])
    maxiter = property(lambda self: self[2])
    restart = property(lambda self: self[3])


def build_amg_preconditioner(matrix: sparse.spmatrix, *, amg: str) -> Any:
    pyamg = _require_pyamg()
    if amg == "ruge_stuben":
        ml = pyamg.ruge_stuben_solver(matrix)
    elif amg == "smoothed_aggregation":
        ml = pyamg.smoothed_aggregation_solver(matrix)
    else:
        raise ValueError("amg must be 'smoothed_aggregation' or 'ruge_stuben'")
    return ml.aspreconditioner()


def solve_csr_pyamg_fgmres(
    matrix: sparse.spmatrix,
    rhs: np.ndarray,
    *,
    preconditioner: Optional[Any] = None,
    amg: str = "smoothed_aggregation",
    tol: float = 1.0e-10,
    maxiter: int = 200,
    restart: int = 30,
) -> LinearSolveResult:
    pyamg = _require_pyamg()
    rhs_np = np.asarray(rhs, dtype=np.float64)
    M = preconditioner if preconditioner is not None else build_amg_preconditioner(matrix, amg=amg)
    residuals: list[float] = []
    t0 = time.perf_counter()
    x, info = pyamg.krylov.fgmres(
        matrix,
        rhs_np,
        tol=float(tol),
        restart=int(restart),
        maxiter=int(maxiter),
        M=M,
        residuals=residuals,
    )
    elapsed = time.perf_counter() - t0
    residual = np.asarray(matrix @ x - rhs_np, dtype=np.float64)
    residual_norm = float(np.linalg.norm(residual))
    relative = residual_norm / max(float(np.linalg.norm(rhs_np)), 1.0e-300)
    return LinearSolveResult(
        solution=np.asarray(x, dtype=np.float64),
        elapsed_s=elapsed,
        info=int(info),
        residual_norm=float(residuals[-1]) if residuals else residual_norm,
        relative_residual=relative,
        iterations=int(len(residuals)),
    )


def _plane_values(values: np.ndarray, plane: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    return np.asarray(arr[int(plane)], dtype=np.float64)


def _assemble_plane_system(
    field_mesh: FieldMeshState,
    systems: PlaneSystemBatch,
    plane: int,
) -> CsrLinearSystem:
    bnd_values = (
        field_mesh.boundary_values
        if systems.boundary_values is None
        else _plane_values(systems.boundary_values, plane)
    )
    return build_field_equation_system(
        field_mesh.mesh,
        co=_plane_values(systems.co, plane),
        xi=_plane_values(systems.xi, plane),
        lambda_=_plane_values(systems.lambda_, plane),
        source=np.asarray(systems.rhs[plane], dtype=np.float64),
        bnd_type_per_row=field_mesh.boundary_types,
        bnd_value_per_row=np.asarray(bnd_values, dtype=np.float64),
        immersed_dirichlet_alpha=field_mesh.immersed_dirichlet_alpha,
    )


def _canonicalize_csr(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """Normalize CSR structure before handing it to linear solvers."""

    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def solve_system_batch_cpu(
    field_mesh: FieldMeshState,
    systems: PlaneSystemBatch,
    solve_config: CpuSolveConfig,
) -> PlaneSolveBatch:
    """Solve one functional system batch on CPU with no persistent mutable state."""

    rhs_batch = np.asarray(systems.rhs, dtype=np.float64)
    out = np.zeros_like(rhs_batch, dtype=np.float64)
    infos: list[int] = []
    residual_norms: list[float] = []
    iterations: list[int] = []
    t0 = time.perf_counter()
    for plane in range(rhs_batch.shape[0]):
        system = _assemble_plane_system(field_mesh, systems, plane)
        matrix = _canonicalize_csr(system.A)
        result = solve_csr_pyamg_fgmres(
            matrix,
            np.asarray(system.b, dtype=np.float64),
            amg=solve_config.amg,
            tol=solve_config.tol,
            maxiter=solve_config.maxiter,
            restart=solve_config.restart,
        )
        if result.info != 0:
            raise RuntimeError(
                "CPU solve failed for %s plane %d: info=%d"
                % (systems.name, plane, result.info)
            )
        out[plane] = result.solution
        infos.append(result.info)
        residual_norms.append(result.residual_norm)
        iterations.append(result.iterations)
    return PlaneSolveBatch(
        values=out,
        elapsed_s=time.perf_counter() - t0,
        info=tuple(infos),
        residual_norm=tuple(residual_norms),
        iterations=tuple(iterations),
    )
