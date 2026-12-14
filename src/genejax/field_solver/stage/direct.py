"""Sparse direct field-equation solver for production-alignment runs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse.linalg import spsolve as jax_spsolve
from scipy import sparse
from scipy.sparse.linalg import spsolve

from genejax.field_solver.equations import (
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax.field_solver.inputs import MaxwellFieldInputs
from genejax.field_solver.operators import materialize_operator_coeffs
from genejax.field_solver.stage.types import (
    EquationSolveDiagnostics,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)


def solve_field_stage_direct(
    field_inputs: MaxwellFieldInputs,
    static,
    caches,
    **kwargs,
) -> FieldSolveOutputs:
    """Solve field equations with the direct implementation for the active backend."""

    jax.config.update("jax_enable_x64", True)

    ohm_inputs = kwargs.get("ohm_inputs")
    n_phi = int(np.asarray(field_inputs.b_qn).shape[0])
    arrays = static.field_solver_arrays
    if "indptr" in arrays and int(arrays.get("nnz", 0)) > 0:
        qn_requests = [
            assemble_quasineutrality_request(
                field_inputs.co_qn[phi_index],
                field_inputs.b_qn[phi_index],
                static,
                caches,
            )
            for phi_index in range(n_phi)
        ]
        amp_requests = [
            assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, caches)
            for phi_index in range(n_phi)
        ]
        phi_values, qn_info = solve_field_requests_direct(qn_requests, static)
        apar_values, amp_info = solve_field_requests_direct(amp_requests, static)
        if ohm_inputs is not None:
            ohm_requests = [
                assemble_ohm_request(
                    ohm_inputs.lambda_ohm[phi_index],
                    ohm_inputs.b_ohm[phi_index],
                    static,
                    caches,
                )
                for phi_index in range(n_phi)
            ]
            epar_output, ohm_info = solve_field_requests_direct(ohm_requests, static)
        else:
            epar_output = None
            ohm_info = _zero_diagnostics(n_phi)
        zeros = np.zeros_like(np.asarray(field_inputs.b_bpar), dtype=np.float64)
        return FieldSolveOutputs(
            phi=phi_values,
            apar=apar_values,
            bpar=zeros,
            epar=epar_output,
            diagnostics=FieldSolveDiagnostics(
                quasineutrality=qn_info,
                ampere=amp_info,
                ohm=ohm_info,
            ),
        )

    qn_requests = []
    amp_requests = []
    ohm_requests = []
    for phi_index in range(n_phi):
        qn_requests.append(
            assemble_quasineutrality_request(
                field_inputs.co_qn[phi_index],
                field_inputs.b_qn[phi_index],
                static,
                caches,
            )
        )
        amp_requests.append(assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, caches))
        if ohm_inputs is not None:
            ohm_requests.append(
                assemble_ohm_request(
                    ohm_inputs.lambda_ohm[phi_index],
                    ohm_inputs.b_ohm[phi_index],
                    static,
                    caches,
                )
            )
    phi_values, qn_info = solve_field_requests_direct(qn_requests, static)
    apar_values, amp_info = solve_field_requests_direct(amp_requests, static)
    if ohm_requests:
        epar_output, ohm_info = solve_field_requests_direct(ohm_requests, static)
    else:
        epar_output = None
        ohm_info = _zero_diagnostics(n_phi)
    zeros = np.zeros_like(np.asarray(field_inputs.b_bpar), dtype=np.float64)
    return FieldSolveOutputs(
        phi=phi_values,
        apar=apar_values,
        bpar=zeros,
        epar=epar_output,
        diagnostics=FieldSolveDiagnostics(
            quasineutrality=qn_info,
            ampere=amp_info,
            ohm=ohm_info,
        ),
    )


def _solve_quasineutrality_batch_direct_csr(field_inputs, static, caches):
    data = jnp.stack(
        [
            _assemble_direct_csr_data(
                field_inputs.co_qn[phi_index],
                caches.quasineutrality["xi_levels"][0],
                caches.quasineutrality["lambda_levels"][0],
                static,
            )
            for phi_index in range(int(np.asarray(field_inputs.b_qn).shape[0]))
        ],
        axis=0,
    )
    rhs = jnp.stack([_assemble_direct_rhs(field_inputs.b_qn[i], static) for i in range(data.shape[0])], axis=0)
    return _solve_csr_data_batch(data, rhs, static)


def _solve_ampere_batch_direct_csr(field_inputs, static, caches):
    requests = [
        assemble_ampere_request(field_inputs.b_amps_law[phi_index], static, caches)
        for phi_index in range(int(np.asarray(field_inputs.b_amps_law).shape[0]))
    ]
    return _solve_field_requests_jax_csr(requests, static)


def _solve_ohm_batch_direct_csr(ohm_inputs, static, caches):
    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    data = jnp.stack(
        [
            _assemble_direct_csr_data(
                caches.ohm["co_levels"][0],
                caches.ohm["xi_levels"][0],
                ohm_inputs.lambda_ohm[phi_index][inner0],
                static,
            )
            for phi_index in range(int(np.asarray(ohm_inputs.b_ohm).shape[0]))
        ],
        axis=0,
    )
    rhs = jnp.stack([_assemble_direct_rhs(ohm_inputs.b_ohm[i], static) for i in range(data.shape[0])], axis=0)
    return _solve_csr_data_batch(data, rhs, static)


def _assemble_direct_csr_data(co, xi, lambda_, static):
    arrays = static.field_solver_arrays
    co = jnp.asarray(co, dtype=jnp.float64)
    xi = jnp.asarray(xi, dtype=jnp.float64)
    lambda_ = jnp.asarray(lambda_, dtype=jnp.float64)
    fes = arrays["fes"]
    co_center = co[fes[:, 4] - 1]
    c0 = co[fes[:, 0] - 1] + co_center
    c1 = co[fes[:, 1] - 1] + co_center
    c2 = co[fes[:, 2] - 1] + co_center
    c3 = co[fes[:, 3] - 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * arrays["spacing_f"] * arrays["spacing_f"])
    xiv = xi * two_h2_inv
    stencil_values = jnp.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    inner_values = jnp.take_along_axis(stencil_values, arrays["inner_order"], axis=1)
    data = jnp.zeros((arrays["nnz"],), dtype=jnp.float64)
    data = data.at[arrays["inner_positions"].reshape(-1)].set(inner_values.reshape(-1))
    data = data.at[arrays["boundary_positions"]].set(arrays["boundary_values"])
    return data.at[arrays["ghost_positions"]].set(1.0)


def _assemble_direct_rhs(source, static):
    arrays = static.field_solver_arrays
    source = jnp.asarray(source, dtype=jnp.float64)
    rhs = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    rhs = rhs.at[arrays["inner0"]].set(source[arrays["inner0"]])
    return rhs.at[arrays["boundary0"]].set(arrays["boundary_rhs"])


def solve_field_requests_direct(requests, static) -> tuple[np.ndarray, EquationSolveDiagnostics]:
    """Solve a batch of assembled field-equation requests."""

    arrays = static.field_solver_arrays
    if "indptr" in arrays and int(arrays.get("nnz", 0)) > 0:
        return _solve_field_requests_jax_csr(requests, static)
    values = []
    infos = []
    for request in requests:
        value, info = solve_field_request_direct(request, static)
        values.append(value)
        infos.append(info)
    return np.stack(values, axis=0), _stack_diagnostics(infos)


def solve_field_request_direct(request, static) -> tuple[np.ndarray, dict[str, float | int]]:
    """Solve one assembled field-equation request with sparse direct algebra."""

    arrays = static.field_solver_arrays
    if "indptr" in arrays and int(arrays.get("nnz", 0)) > 0:
        return _solve_field_request_jax_csr(request, static)
    matrix = _request_matrix(request, static)
    rhs = np.asarray(request.rhs, dtype=np.float64)
    solution = np.asarray(spsolve(matrix.tocsc(), rhs), dtype=np.float64)
    residual = np.asarray(matrix @ solution - rhs, dtype=np.float64)
    residual_norm = float(np.linalg.norm(residual))
    relative_residual = residual_norm / max(float(np.linalg.norm(rhs)), 1.0e-300)
    return solution, {
        "max_residual_norm": residual_norm,
        "max_relative_residual": relative_residual,
        "iterations": 1,
    }


def _solve_field_request_jax_csr(request, static) -> tuple[np.ndarray, dict[str, float | int]]:
    data = _request_csr_data(request, static)
    rhs = jnp.asarray(request.rhs, dtype=jnp.float64)
    solution = _csr_solver(static)(data, rhs)
    _check_direct_solution(solution)
    residual = _csr_matvec(data, solution, static) - rhs
    residual_norm = jnp.linalg.norm(residual)
    relative_residual = residual_norm / jnp.maximum(jnp.linalg.norm(rhs), jnp.asarray(1.0e-300, dtype=jnp.float64))
    return np.asarray(solution, dtype=np.float64), {
        "max_residual_norm": float(residual_norm),
        "max_relative_residual": float(relative_residual),
        "iterations": 0,
    }


def _solve_field_requests_jax_csr(requests, static) -> tuple[np.ndarray, EquationSolveDiagnostics]:
    data = jnp.stack([_request_csr_data(request, static) for request in requests], axis=0)
    rhs = jnp.stack([jnp.asarray(request.rhs, dtype=jnp.float64) for request in requests], axis=0)
    return _solve_csr_data_batch(data, rhs, static)


def _solve_csr_data_batch(data, rhs, static) -> tuple[np.ndarray, EquationSolveDiagnostics]:
    solver = _csr_solver(static)

    def solve_one(items):
        plane_data, plane_rhs = items
        solution = solver(plane_data, plane_rhs)
        residual = _csr_matvec(plane_data, solution, static) - plane_rhs
        residual_norm = jnp.linalg.norm(residual)
        relative_residual = residual_norm / jnp.maximum(
            jnp.linalg.norm(plane_rhs),
            jnp.asarray(1.0e-300, dtype=jnp.float64),
        )
        return solution, (residual_norm, relative_residual, jnp.asarray(0, dtype=jnp.int32))

    solution, diagnostics = jax.lax.map(solve_one, (data, rhs))
    _check_direct_solution(solution)
    return np.asarray(solution, dtype=np.float64), EquationSolveDiagnostics(
        max_residual_norm=np.asarray(diagnostics[0], dtype=np.float64),
        max_relative_residual=np.asarray(diagnostics[1], dtype=np.float64),
        iterations=np.asarray(diagnostics[2], dtype=np.int32),
    )


def _uses_rocm() -> bool:
    # Both CUDA and ROCm report device.platform == "gpu".
    return "rocm" in jax.devices()[0].client.platform_version.lower()


def _csr_solver(static):
    if _uses_rocm():
        return static.native_direct_solver
    arrays = static.field_solver_arrays

    def solve(data, rhs):
        return jax_spsolve(
            data, jnp.asarray(arrays["indices"], dtype=jnp.int32),
            jnp.asarray(arrays["indptr"], dtype=jnp.int32), rhs,
            tol=1.0e-12, reorder=1,
        )

    return solve


def _check_direct_solution(solution):
    if not np.all(np.isfinite(np.asarray(solution))):
        raise np.linalg.LinAlgError("direct field solve failed: singular matrix or nonfinite solution")


def _request_csr_data(request, static):
    arrays = static.field_solver_arrays
    coeffs = jnp.asarray(materialize_operator_coeffs(request.coeffs), dtype=jnp.float64)
    inner_values = jnp.take_along_axis(coeffs, jnp.asarray(arrays["inner_order"], dtype=jnp.int32), axis=1)
    data = jnp.zeros((int(arrays["nnz"]),), dtype=jnp.float64)
    data = data.at[jnp.asarray(arrays["inner_positions"], dtype=jnp.int32).reshape(-1)].set(inner_values.reshape(-1))
    data = data.at[jnp.asarray(arrays["boundary_positions"], dtype=jnp.int32)].set(
        jnp.asarray(arrays["boundary_values"], dtype=jnp.float64)
    )
    return data.at[jnp.asarray(arrays["ghost_positions"], dtype=jnp.int32)].set(1.0)


def _csr_matvec(data, x, static):
    arrays = static.field_solver_arrays
    products = data * x[jnp.asarray(arrays["indices"], dtype=jnp.int32)]
    return jnp.zeros((int(arrays["n_points"]),), dtype=jnp.float64).at[
        jnp.asarray(arrays["row_ids"], dtype=jnp.int32)
    ].add(products)


def _request_matrix(request, static) -> sparse.csr_matrix:
    arrays = static.field_solver_arrays
    n_points = int(arrays["n_points"])
    rows = []
    cols = []
    values = []
    inner0 = np.asarray(arrays["inner0"], dtype=np.int64)
    fes0 = np.asarray(arrays["fes"], dtype=np.int64) - 1
    coeffs = np.asarray(materialize_operator_coeffs(request.coeffs), dtype=np.float64)
    for local_row, point0 in enumerate(inner0):
        for stencil_index in range(5):
            rows.append(int(point0))
            cols.append(int(fes0[local_row, stencil_index]))
            values.append(float(coeffs[local_row, stencil_index]))
    for point0 in np.asarray(arrays["boundary0"], dtype=np.int64):
        rows.append(int(point0))
        cols.append(int(point0))
        values.append(1.0)
    for point0 in np.asarray(arrays["ghost0"], dtype=np.int64):
        rows.append(int(point0))
        cols.append(int(point0))
        values.append(1.0)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(n_points, n_points))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def _stack_diagnostics(infos: list[dict[str, float | int]]) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=np.asarray([info["max_residual_norm"] for info in infos]),
        max_relative_residual=np.asarray([info["max_relative_residual"] for info in infos]),
        iterations=np.asarray([info["iterations"] for info in infos], dtype=np.int32),
    )


def _zero_diagnostics(n_phi: int) -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=np.zeros(n_phi),
        max_relative_residual=np.zeros(n_phi),
        iterations=np.zeros(n_phi, dtype=np.int32),
    )
