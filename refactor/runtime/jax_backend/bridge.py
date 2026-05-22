"""Host solver bridge for JAX-assembled field systems."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from ..fields.solve import _assembly_template
from ..types import StaticContext


def materialize_assembled_systems(*systems):
    """Transfer several JAX-assembled systems to host in one synchronization."""

    import jax

    return jax.device_get(systems)


def solve_assembled_host(
    context: StaticContext,
    data,
    rhs,
    *,
    solver: str,
    equation: str,
):
    """Solve one JAX-assembled CSR system through the current host solver."""

    from refactor.field_equations.cpu_executor import build_amg_preconditioner, solve_csr_pyamg_fgmres
    from scipy.sparse.linalg import spsolve

    matrix, rhs_np = _matrix_rhs_from_assembled(context, data, rhs)
    if solver == "direct":
        solution = np.asarray(spsolve(matrix.tocsc(), rhs_np), dtype=np.float64)
        residual = np.asarray(matrix @ solution - rhs_np, dtype=np.float64)
        residual_norm = float(np.linalg.norm(residual))
        relative = residual_norm / max(float(np.linalg.norm(rhs_np)), 1.0e-300)
        return solution, {
            "solver": "scipy.sparse.linalg.spsolve",
            "residual_norm": residual_norm,
            "relative_residual": relative,
            "matrix_n": int(matrix.shape[0]),
            "matrix_nnz": int(matrix.nnz),
            "equation": equation,
            "assembly": "jax",
        }
    if solver != "iterative":
        raise ValueError(f"unsupported host bridge solver: {solver!r}")
    tol = 1.0e-10
    maxiter = 200
    restart = 30
    amg = "smoothed_aggregation"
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
        rhs_np,
        preconditioner=preconditioner,
        amg=amg,
        tol=tol,
        maxiter=maxiter,
        restart=restart,
    )
    if result.info != 0:
        raise RuntimeError(f"iterative field solve failed: info={result.info}")
    return np.asarray(result.solution, dtype=np.float64), {
        "solver": "pyamg.krylov.fgmres",
        "preconditioner": f"pyamg.{amg}",
        "tol": tol,
        "maxiter": maxiter,
        "restart": restart,
        "iterations": int(result.iterations),
        "info": int(result.info),
        "residual_norm": float(result.residual_norm),
        "relative_residual": float(result.relative_residual),
        "matrix_n": int(matrix.shape[0]),
        "matrix_nnz": int(matrix.nnz),
        "equation": equation,
        "preconditioner_rebuilt": bool(rebuilt_preconditioner),
        "assembly": "jax",
    }


def _matrix_rhs_from_assembled(context: StaticContext, data, rhs):
    """Wrap an assembled data buffer with the cached CSR structure."""

    template = _assembly_template(context)
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    host_template = cache.setdefault("jax_bridge_host_template", {})
    indices = host_template.get("indices")
    indptr = host_template.get("indptr")
    if indices is None or indptr is None:
        indices = np.asarray(template["indices"], dtype=np.int32)
        indptr = np.asarray(template["indptr"], dtype=np.int32)
        host_template["indices"] = indices
        host_template["indptr"] = indptr
    data_np = np.asarray(data, dtype=np.float64)
    rhs_np = np.asarray(rhs, dtype=np.float64)
    matrix = sparse.csr_matrix(
        (data_np, indices, indptr),
        shape=(template["mesh"].n_points, template["mesh"].n_points),
        copy=False,
    )
    return matrix, rhs_np


def compact_solver_info(infos: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_planes": len(infos),
        "max_residual_norm": max(_nested_float(info, "residual_norm") for info in infos),
        "max_relative_residual": max(_nested_float(info, "relative_residual") for info in infos),
        "raw": infos,
    }


def _nested_float(value: Any, key: str) -> float:
    if isinstance(value, dict):
        matches = [
            _nested_float(item, key)
            for item in value.values()
            if isinstance(item, dict)
        ]
        if key in value:
            matches.append(float(value[key]))
        return max(matches) if matches else 0.0
    return 0.0
