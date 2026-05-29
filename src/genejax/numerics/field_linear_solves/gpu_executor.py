"""GPU executor for functional field-equation system batches."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import sparse

from .amgx_backend import AmgxSession, solve_csr_with_amgx
from .csr_assembly import build_field_equation_system
from .types import (
    CsrLinearSystem,
    FieldMeshState,
    LinearSolveResult,
    PlaneSolveBatch,
    PlaneSystemBatch,
)


class GpuSolveConfig(tuple):
    """Immutable GPU solve config."""

    __slots__ = ()
    _fields = ("tol", "maxiter", "amgx_mode", "amgx_config", "gpu_device_index")

    def __new__(
        cls,
        tol=1.0e-10,
        maxiter=200,
        amgx_mode="dDDI",
        amgx_config=None,
        gpu_device_index=0,
    ):
        config_path = None if amgx_config is None else Path(amgx_config).resolve()
        return tuple.__new__(
            cls,
            (float(tol), int(maxiter), str(amgx_mode), config_path, int(gpu_device_index)),
        )

    tol = property(lambda self: self[0])
    maxiter = property(lambda self: self[1])
    amgx_mode = property(lambda self: self[2])
    amgx_config = property(lambda self: self[3])
    gpu_device_index = property(lambda self: self[4])


def _amgx_info_success(info: Any, relative_residual: float) -> bool:
    if not np.isfinite(relative_residual):
        return False
    if isinstance(info, (int, np.integer)):
        return int(info) == 0
    if isinstance(info, str):
        tag = info.strip().lower()
        if any(word in tag for word in ("diverged", "failed", "failure", "error")):
            return False
        if tag == "not_converged":
            return True
        if "converged" in tag or tag in ("success", "ok"):
            return True
    return True


def solve_csr_amgx(
    matrix: sparse.spmatrix,
    rhs: np.ndarray,
    *,
    tol: float,
    maxiter: int,
    amgx_mode: str,
    amgx_config: Optional[Path],
    gpu_device_index: int,
    session: Optional[AmgxSession] = None,
) -> LinearSolveResult:
    t0 = time.perf_counter()
    rhs_np = np.asarray(rhs, dtype=np.float64)
    if session is None:
        solution, stats = solve_csr_with_amgx(
            matrix,
            rhs_np,
            tolerance=float(tol),
            maxiter=int(maxiter),
            mode=str(amgx_mode),
            device_index=int(gpu_device_index),
            config_path=amgx_config,
        )
    else:
        solution, stats = session.solve_system(matrix, rhs_np, reuse_structure=True)
    elapsed = time.perf_counter() - t0
    sol_np = np.asarray(solution, dtype=np.float64)
    residual = np.asarray(matrix @ sol_np - rhs_np, dtype=np.float64)
    residual_norm = float(np.linalg.norm(residual))
    relative = residual_norm / max(float(np.linalg.norm(rhs_np)), 1.0e-300)
    info_raw = stats.get("info", 0)
    success = _amgx_info_success(info_raw, relative)
    return LinearSolveResult(
        solution=sol_np,
        elapsed_s=elapsed,
        info=0 if success else 1,
        residual_norm=residual_norm,
        relative_residual=relative,
        iterations=int(stats.get("iterations", 0)),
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


def solve_system_batch_gpu(
    field_mesh: FieldMeshState,
    systems: PlaneSystemBatch,
    solve_config: GpuSolveConfig,
) -> PlaneSolveBatch:
    """Solve one functional system batch on GPU with local AMGX sessions."""

    rhs_batch = np.asarray(systems.rhs, dtype=np.float64)
    out = np.zeros_like(rhs_batch, dtype=np.float64)
    infos: list[int] = []
    residual_norms: list[float] = []
    iterations: list[int] = []
    sessions: list[AmgxSession] = []
    t0 = time.perf_counter()
    try:
        for plane in range(rhs_batch.shape[0]):
            system = _assemble_plane_system(field_mesh, systems, plane)
            matrix = _canonicalize_csr(system.A)
            session = AmgxSession(
                tolerance=solve_config.tol,
                maxiter=solve_config.maxiter,
                mode=solve_config.amgx_mode,
                device_index=solve_config.gpu_device_index,
                config_path=solve_config.amgx_config,
            )
            sessions.append(session)
            result = solve_csr_amgx(
                matrix,
                np.asarray(system.b, dtype=np.float64),
                tol=solve_config.tol,
                maxiter=solve_config.maxiter,
                amgx_mode=solve_config.amgx_mode,
                amgx_config=solve_config.amgx_config,
                gpu_device_index=solve_config.gpu_device_index,
                session=session,
            )
            if result.info != 0:
                raise RuntimeError(
                    "GPU solve failed for %s plane %d: relres=%.3e"
                    % (systems.name, plane, result.relative_residual)
                )
            out[plane] = result.solution
            infos.append(result.info)
            residual_norms.append(result.residual_norm)
            iterations.append(result.iterations)
    finally:
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass
    return PlaneSolveBatch(
        values=out,
        elapsed_s=time.perf_counter() - t0,
        info=tuple(infos),
        residual_norm=tuple(residual_norms),
        iterations=tuple(iterations),
    )
