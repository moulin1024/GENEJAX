"""Ohm-law moment and direct-solve surrogate for the runtime."""

from __future__ import annotations

from typing import Any

import numpy as np

from .solve import _runtime_field_mesh, _solve_direct, _solve_iterative
from ...types import SimulationState, SpeciesState, StaticContext
from ..operators.vlasov_rhs import centered_vp_derivative


def compute_ohms_law_inputs(
    state: SimulationState,
    static_derivative: tuple[SpeciesState, ...],
    context: StaticContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GENEX ``op_mom_ohms_law_cpu_s`` buffers on one plane."""

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    weights = _ohms_law_weight_cache(context)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    not_in_target = np.asarray(
        context.metadata.get("mesh_masks", {}).get("not_in_target", np.ones(n_mesh)),
        dtype=np.float64,
    )
    lambda_full = np.zeros(n_mesh, dtype=np.float64)
    b_full = np.zeros(n_mesh, dtype=np.float64)
    derivative_by_name = {item.name: item.distribution for item in static_derivative}
    lambda_weights = weights["lambda"]
    b_weights = weights["b"]

    for species_index, item in enumerate(state.species):
        f = np.asarray(item.distribution, dtype=np.float64)
        dfdt = np.asarray(derivative_by_name[item.name], dtype=np.float64)
        dfdvp = centered_vp_derivative(f, context.velocity.vp)
        lambda_full += np.einsum("ijk,ijk->i", lambda_weights[species_index], dfdvp, optimize=True)
        b_full += np.einsum("ijk,ijk->i", b_weights[species_index], dfdt, optimize=True)

    b_full = np.where(is_compute == 1.0, b_full, 0.0)
    lambda_full = np.where(is_compute == 1.0, lambda_full, 0.0)
    lambda_full = np.where((is_compute != 1.0) & (not_in_target == 0.0), 1.0, lambda_full)
    return lambda_full, b_full


def _ohms_law_weight_cache(context: StaticContext) -> dict[str, np.ndarray]:
    cache = context.metadata.setdefault("_ohms_law_input_cache", {})
    if cache:
        return cache

    abs_b = np.asarray(context.equilibrium.fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(context.equilibrium.derived_geometry["curl_normb_y"], dtype=np.float64)
    vp = np.asarray(context.velocity.vp, dtype=np.float64)
    muw = np.asarray(context.velocity.mu_weights, dtype=np.float64)
    vpw = np.asarray(context.velocity.vp_weights, dtype=np.float64)
    lambda_weights = []
    b_weights = []
    for species in context.run.species:
        charge = float(species.charge)
        mass = float(species.mass)
        temp_scaling = float(species.temp_scaling)
        prefac_bps = (
            np.sqrt(2.0 * mass * temp_scaling)
            * float(context.run.normalization.rho_ref)
            / (charge * float(context.run.normalization.l_ref))
        )
        prefac_norm_lambda = (
            float(context.run.normalization.beta_ref) / 2.0 * charge * charge / mass
        )
        prefac_norm_b = (
            float(context.run.normalization.beta_ref)
            / 2.0
            * charge
            * np.sqrt(2.0 * temp_scaling / mass)
        )
        bps = abs_b[:, None, None] + prefac_bps * vp[None, :, None] * curl_normb_y[:, None, None]
        area_vp = np.pi * vpw[None, :, None] * muw[None, None, :] * vp[None, :, None] * bps
        lambda_weights.append(-prefac_norm_lambda * area_vp)
        b_weights.append(prefac_norm_b * area_vp)
    cache.update(
        {
            "lambda": np.asarray(lambda_weights, dtype=np.float64),
            "b": np.asarray(b_weights, dtype=np.float64),
        }
    )
    return cache


def solve_ohms_law_direct(
    state: SimulationState,
    static_derivative: tuple[SpeciesState, ...],
    context: StaticContext,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Ohm's law for ``E_parallel`` with the deterministic direct solver."""

    mesh = _runtime_field_mesh(context)
    inner0 = np.asarray(mesh.inner_indices, dtype=np.int64) - 1
    lambda_full, b_full = compute_ohms_law_inputs(state, static_derivative, context)
    not_in_target = np.asarray(context.metadata["mesh_masks"]["not_in_target"], dtype=np.float64)
    jacobian = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64)
    target = not_in_target[inner0] != 1.0
    xi = np.where(
        target,
        0.0,
        (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2
        / jacobian[inner0],
    )
    lambda_inner = lambda_full[inner0]
    e_parallel, info = _solve_direct(
        context=context,
        co=jacobian,
        xi=xi,
        lambda_=lambda_inner,
        source=b_full,
    )
    return e_parallel, {
        "schema": "genejax.refactor.runtime.ohms_law.direct.v1",
        "lambda_max_abs": float(np.max(np.abs(lambda_full))),
        "b_max_abs": float(np.max(np.abs(b_full))),
        "direct_solver": info,
    }


def solve_ohms_law_iterative(
    state: SimulationState,
    static_derivative: tuple[SpeciesState, ...],
    context: StaticContext,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Ohm's law for ``E_parallel`` with cached iterative AMG/FGMRES."""

    return _solve_ohms_law_with_solver(
        state,
        static_derivative,
        context,
        solve=_solve_iterative,
        schema="genejax.refactor.runtime.ohms_law.iterative.v1",
        info_key="iterative_solver",
    )


def solve_ohms_law(
    state: SimulationState,
    static_derivative: tuple[SpeciesState, ...],
    context: StaticContext,
    *,
    backend: str = "iterative",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Ohm's law with the selected runtime backend."""

    if backend == "iterative":
        return solve_ohms_law_iterative(state, static_derivative, context)
    if backend == "direct":
        return solve_ohms_law_direct(state, static_derivative, context)
    raise ValueError(f"unsupported ohms_law_backend: {backend!r}")


def _solve_ohms_law_with_solver(
    state: SimulationState,
    static_derivative: tuple[SpeciesState, ...],
    context: StaticContext,
    *,
    solve,
    schema: str,
    info_key: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    mesh = _runtime_field_mesh(context)
    inner0 = np.asarray(mesh.inner_indices, dtype=np.int64) - 1
    lambda_full, b_full = compute_ohms_law_inputs(state, static_derivative, context)
    not_in_target = np.asarray(context.metadata["mesh_masks"]["not_in_target"], dtype=np.float64)
    jacobian = np.asarray(context.equilibrium.fields["jacobian"], dtype=np.float64)
    target = not_in_target[inner0] != 1.0
    xi = np.where(
        target,
        0.0,
        (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2
        / jacobian[inner0],
    )
    lambda_inner = lambda_full[inner0]
    e_parallel, info = solve(
        context=context,
        co=jacobian,
        xi=xi,
        lambda_=lambda_inner,
        source=b_full,
        equation="ohms_law",
    )
    return e_parallel, {
        "schema": schema,
        "lambda_max_abs": float(np.max(np.abs(lambda_full))),
        "b_max_abs": float(np.max(np.abs(b_full))),
        info_key: info,
    }
