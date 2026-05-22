"""Field solvers for the functional runtime."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from refactor.field_equations.cpu_executor import build_amg_preconditioner, solve_csr_pyamg_fgmres
from refactor.field_equations.csr_assembly import (
    BND_TYPE_DIRICHLET_ZERO,
    _fill_boundary_values,
    _fill_ghost_values,
    _fill_inner_values,
    allocate_eq_matrix,
    compute_boundary_row_data,
    compute_field_equation_stencil,
)
from refactor.field_equations.types import FieldEquationMesh

from .inputs import compute_field_equation_inputs
from ..types import FieldEquationInputs, FieldState, SimulationState, StaticContext


def _runtime_field_mesh(context: StaticContext) -> FieldEquationMesh:
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    if "mesh" in cache:
        return cache["mesh"]
    data = context.metadata["field_mesh"]
    n_points = int(data["cart_i"].size)
    spacing = float(context.run.mesh.spacing_rz)
    mesh = FieldEquationMesh(
        lvl=1,
        lvst=1,
        spacing_f=spacing,
        spacing_c=spacing,
        size_neighbor=2,
        size_ghost_layer=0,
        xmin=float(context.equilibrium.mesh_plane.xmin),
        ymin=float(context.equilibrium.mesh_plane.ymin),
        nx_f=int(np.max(data["cart_i"])),
        ny_f=int(np.max(data["cart_j"])),
        cart_i=np.asarray(data["cart_i"], dtype=np.int32),
        cart_j=np.asarray(data["cart_j"], dtype=np.int32),
        pinfo=np.asarray(data["pinfo"], dtype=np.int32),
        district=np.asarray(data["district"], dtype=np.int32),
        inner_indices=np.asarray(data["inner_indices"], dtype=np.int32),
        boundary_indices=np.asarray(data["boundary_indices"], dtype=np.int32),
        ghost_indices=np.asarray(data["ghost_indices"], dtype=np.int32),
        index_neighbor=np.asarray(data["index_neighbor"], dtype=np.int32),
        n_points=n_points,
        n_points_inner=int(data["inner_indices"].size),
        n_points_boundary=int(data["boundary_indices"].size),
        n_points_ghost=int(data["ghost_indices"].size),
        metadata=(("source", "runtime.mesh_nc"),),
    )
    cache["mesh"] = mesh
    return mesh


def _xi_lambda_from_not_in_target(context: StaticContext, *, equation: str) -> tuple[np.ndarray, np.ndarray]:
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    xi_key = f"{equation}_xi_lambda"
    if xi_key in cache:
        return cache[xi_key]
    mesh = _runtime_field_mesh(context)
    inner0 = np.asarray(mesh.inner_indices, dtype=np.int64) - 1
    not_in_target = np.asarray(context.metadata["mesh_masks"]["not_in_target"], dtype=np.float64)
    jacobian = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64)
    target = not_in_target[inner0] != 1.0
    if equation == "quasineutrality":
        xi_non_target = 1.0 / jacobian[inner0]
    elif equation == "ampere":
        xi_non_target = (
            (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2
            / jacobian[inner0]
        )
    else:
        raise ValueError(f"unknown field equation: {equation!r}")
    xi = np.where(target, 0.0, xi_non_target)
    lambda_ = np.where(target, 1.0, 0.0)
    result = xi.astype(np.float64, copy=False), lambda_.astype(np.float64, copy=False)
    cache[xi_key] = result
    return result


def _assembly_template(context: StaticContext) -> dict[str, Any]:
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    if "assembly_template" in cache:
        return cache["assembly_template"]
    mesh = _runtime_field_mesh(context)
    boundary_types = np.full(mesh.n_points_boundary, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
    boundary_values = np.zeros(mesh.n_points_boundary, dtype=np.float64)
    fes = compute_field_equation_stencil(mesh)
    boundary_rows = compute_boundary_row_data(mesh)
    indptr, indices, row_order = allocate_eq_matrix(mesh, fes, boundary_rows)
    template = {
        "mesh": mesh,
        "boundary_types": boundary_types,
        "boundary_values": boundary_values,
        "fes": fes,
        "boundary_rows": boundary_rows,
        "indptr": indptr,
        "indices": indices,
        "row_order": row_order,
    }
    cache["assembly_template"] = template
    cache.setdefault("preconditioners", {})
    return template


def _assemble_cached_system(
    context: StaticContext,
    *,
    co: np.ndarray,
    xi: np.ndarray,
    lambda_: np.ndarray,
    source: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    template = _assembly_template(context)
    mesh = template["mesh"]
    indptr = template["indptr"]
    indices = template["indices"]
    val = np.zeros(int(indptr[-1]), dtype=np.float64)
    _fill_inner_values(
        val,
        indptr,
        template["row_order"],
        mesh,
        template["fes"],
        np.asarray(co, dtype=np.float64),
        np.asarray(xi, dtype=np.float64),
        np.asarray(lambda_, dtype=np.float64),
        float(mesh.spacing_f),
    )
    _fill_boundary_values(
        val,
        indptr,
        template["row_order"],
        mesh,
        template["boundary_rows"],
        template["boundary_types"],
    )
    _fill_ghost_values(val, indptr, mesh)
    matrix = sparse.csr_matrix((val, indices, indptr), shape=(mesh.n_points, mesh.n_points), copy=False)

    b = np.zeros(mesh.n_points, dtype=np.float64)
    source_np = np.asarray(source, dtype=np.float64)
    b[mesh.inner_indices - 1] = source_np[mesh.inner_indices - 1]
    b[mesh.boundary_indices - 1] = template["boundary_values"]
    return matrix, b


def reset_field_solver_preconditioners(
    context: StaticContext,
    *,
    equation: str | None = None,
) -> None:
    """Drop cached AMG preconditioners, optionally for one equation only."""

    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    preconditioners = cache.setdefault("preconditioners", {})
    if equation is None:
        preconditioners.clear()
        return
    for key in list(preconditioners):
        if key and key[0] == str(equation):
            del preconditioners[key]


def _solve_direct(
    *,
    context: StaticContext,
    co: np.ndarray,
    xi: np.ndarray,
    lambda_: np.ndarray,
    source: np.ndarray,
    equation: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix, rhs = _assemble_cached_system(context, co=co, xi=xi, lambda_=lambda_, source=source)
    t0 = time.perf_counter()
    solution = np.asarray(spsolve(matrix.tocsc(), rhs), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    residual = np.asarray(matrix @ solution - rhs, dtype=np.float64)
    residual_norm = float(np.linalg.norm(residual))
    relative = residual_norm / max(float(np.linalg.norm(rhs)), 1.0e-300)
    return solution, {
        "elapsed_s": elapsed,
        "residual_norm": residual_norm,
        "relative_residual": relative,
        "solver": "scipy.sparse.linalg.spsolve",
        "matrix_n": int(matrix.shape[0]),
        "matrix_nnz": int(matrix.nnz),
        "equation": equation,
    }


def _solve_iterative(
    *,
    context: StaticContext,
    co: np.ndarray,
    xi: np.ndarray,
    lambda_: np.ndarray,
    source: np.ndarray,
    tol: float = 1.0e-10,
    maxiter: int = 200,
    restart: int = 30,
    amg: str = "smoothed_aggregation",
    equation: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix, rhs = _assemble_cached_system(context, co=co, xi=xi, lambda_=lambda_, source=source)
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    preconditioner_key = (str(equation), str(amg), float(tol), int(maxiter), int(restart))
    preconditioner_cache = context.metadata.setdefault("_runtime_field_solver_cache", {}).setdefault(
        "preconditioners",
        {},
    )
    preconditioner = preconditioner_cache.get(preconditioner_key)
    rebuilt_preconditioner = False
    if preconditioner is None:
        preconditioner = build_amg_preconditioner(matrix, amg=amg)
        preconditioner_cache[preconditioner_key] = preconditioner
        rebuilt_preconditioner = True
    result = solve_csr_pyamg_fgmres(
        matrix,
        rhs,
        preconditioner=preconditioner,
        amg=amg,
        tol=tol,
        maxiter=maxiter,
        restart=restart,
    )
    if result.info != 0 and not rebuilt_preconditioner:
        preconditioner = build_amg_preconditioner(matrix, amg=amg)
        preconditioner_cache[preconditioner_key] = preconditioner
        rebuilt_preconditioner = True
        result = solve_csr_pyamg_fgmres(
            matrix,
            rhs,
            preconditioner=preconditioner,
            amg=amg,
            tol=tol,
            maxiter=maxiter,
            restart=restart,
        )
    if result.info != 0:
        raise RuntimeError(f"iterative field solve failed: info={result.info}")
    return np.asarray(result.solution, dtype=np.float64), {
        "elapsed_s": float(result.elapsed_s),
        "residual_norm": float(result.residual_norm),
        "relative_residual": float(result.relative_residual),
        "solver": "pyamg.krylov.fgmres",
        "preconditioner": f"pyamg.{amg}",
        "tol": float(tol),
        "maxiter": int(maxiter),
        "restart": int(restart),
        "iterations": int(result.iterations),
        "info": int(result.info),
        "matrix_n": int(matrix.shape[0]),
        "matrix_nnz": int(matrix.nnz),
        "equation": equation,
        "preconditioner_rebuilt": bool(rebuilt_preconditioner),
    }


def _solve_fields_with_backend(
    state: SimulationState,
    context: StaticContext,
    field_inputs: FieldEquationInputs | None,
    *,
    backend: str,
) -> tuple[FieldState, dict[str, Any]]:
    inputs = compute_field_equation_inputs(state, context) if field_inputs is None else field_inputs
    qn_xi, qn_lambda = _xi_lambda_from_not_in_target(context, equation="quasineutrality")
    amp_xi, amp_lambda = _xi_lambda_from_not_in_target(context, equation="ampere")
    solve = _solve_direct if backend == "direct" else _solve_iterative
    phi, qn_info = solve(
        context=context,
        co=inputs.co_qn,
        xi=qn_xi,
        lambda_=qn_lambda,
        source=inputs.b_qn,
        equation="quasineutrality",
    )
    apar, amp_info = solve(
        context=context,
        co=np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64),
        xi=amp_xi,
        lambda_=amp_lambda,
        source=inputs.b_amps_law,
        equation="ampere",
    )
    if context.run.gyrokinetic_system.with_bpar:
        bpar = np.asarray(inputs.b_bpar, dtype=np.float64).copy()
        bpar_solver = "copy_b_bpar"
    else:
        bpar = np.zeros_like(inputs.b_bpar, dtype=np.float64)
        bpar_solver = "disabled_by_with_bpar"
    return (
        FieldState(phi=phi, apar=apar, bpar=bpar),
        {
            "schema": f"genejax.refactor.runtime.field_solve.{backend}.v1",
            "quasineutrality": qn_info,
            "ampere": amp_info,
            "bpar": {"solver": bpar_solver, "max_abs": float(np.max(np.abs(bpar)))},
        },
    )


def solve_fields(
    state: SimulationState,
    context: StaticContext,
    field_inputs: FieldEquationInputs | None = None,
) -> tuple[FieldState, dict[str, Any]]:
    """Solve ``phi`` and ``A_par`` with the runtime iterative solver."""

    return _solve_fields_with_backend(state, context, field_inputs, backend="iterative")


def solve_fields_direct(
    state: SimulationState,
    context: StaticContext,
    field_inputs: FieldEquationInputs | None = None,
) -> tuple[FieldState, dict[str, Any]]:
    """Solve ``phi`` and ``A_par`` with a deterministic sparse direct solver."""

    return _solve_fields_with_backend(state, context, field_inputs, backend="direct")


def with_solved_fields(
    state: SimulationState,
    context: StaticContext,
    field_inputs: FieldEquationInputs | None = None,
) -> SimulationState:
    """Return ``state`` with fields filled by the runtime iterative solve."""

    fields, info = solve_fields(state, context, field_inputs)
    return replace(
        state,
        fields=fields,
        metadata={
            **state.metadata,
            "fields_state": "iterative_solve",
            "field_solve": info,
        },
    )


def with_solved_fields_direct(
    state: SimulationState,
    context: StaticContext,
    field_inputs: FieldEquationInputs | None = None,
) -> SimulationState:
    """Return ``state`` with fields filled by the deterministic direct solve."""

    fields, info = solve_fields_direct(state, context, field_inputs)
    return replace(
        state,
        fields=fields,
        metadata={
            **state.metadata,
            "fields_state": "direct_solve",
            "field_solve": info,
        },
    )
