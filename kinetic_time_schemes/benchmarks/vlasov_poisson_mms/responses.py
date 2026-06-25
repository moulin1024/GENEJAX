"""Galerkin response helpers for the Vlasov-Poisson MMS benchmark."""

from __future__ import annotations

from ...array_backend import np

from ... import galerkin
from ...mms.vlasov_poisson.problem import (
    Array,
    Grid,
    derivative_x,
    poisson_operator,
)
from .types import ResponseBasis, RunConfig


def orthonormal_field_basis(grid: Grid,
                            response_basis: ResponseBasis,
                            tolerance: float) -> Array | None:
    return galerkin.orthonormalize(response_basis.fields,
                                   weight=grid.dx,
                                   tolerance=tolerance)


def recycled_poisson_response(grid: Grid,
                              residual_charge: Array,
                              response_basis: ResponseBasis,
                              config: RunConfig) -> Array:
    basis = orthonormal_field_basis(grid,
                                    response_basis,
                                    config.subspace_tolerance)
    if basis is None:
        return np.zeros_like(residual_charge)
    residual = residual_charge - np.mean(residual_charge)
    return config.subspace_theta * galerkin.projected_operator_response(
        basis,
        residual,
        lambda vector: poisson_operator(grid) @ vector,
        weight=grid.dx,
        ridge=config.subspace_ridge,
    )


def residual_minimizing_poisson_correction(grid: Grid,
                                           predicted_phi: Array,
                                           stage_charge: Array,
                                           response_basis: ResponseBasis,
                                           config: RunConfig) -> Array:
    """Minimize the current stage Poisson residual in the field subspace.

    Given a predicted potential phi_pred and stage charge q_stage, compute

        argmin_delta || q_stage - L(phi_pred + delta) ||_x,
        delta in span(response_basis.fields),

    where L = -d_xx.  This uses only operator applications to recycled field
    vectors, not a fresh Poisson solve.
    """
    basis = orthonormal_field_basis(grid,
                                    response_basis,
                                    config.subspace_tolerance)
    if basis is None:
        return np.zeros_like(predicted_phi)

    operator = poisson_operator(grid)
    residual = stage_charge - np.mean(stage_charge)
    correction = galerkin.residual_minimizing_correction(
        basis,
        predicted_phi,
        residual,
        lambda vector: operator @ vector,
        weight=grid.dx,
        ridge=config.subspace_ridge,
    )
    return config.subspace_theta * correction


def append_response_pair(grid: Grid,
                         basis: ResponseBasis,
                         phi_defect: Array,
                         charge_defect: Array,
                         config: RunConfig) -> None:
    memory = galerkin.GalerkinMemory(basis.fields, basis.sources)
    galerkin.append_memory_pair(
        memory,
        phi_defect,
        charge_defect,
        weight=grid.dx,
        tolerance=config.subspace_tolerance,
        max_rank=config.subspace_rank,
    )


def efield_from_phi_correction(grid: Grid, phi_correction: Array) -> Array:
    return -derivative_x(grid, phi_correction)


def response_quality(grid: Grid,
                     response_basis: ResponseBasis,
                     charge_defect: Array,
                     config: RunConfig) -> float:
    if not response_basis.sources:
        return 1.0
    return galerkin.source_projection_residual(
        response_basis.sources,
        charge_defect,
        weight=grid.dx,
        ridge=config.subspace_ridge,
        source_floor=max(config.subspace_tolerance, 1.0e-14),
    )
