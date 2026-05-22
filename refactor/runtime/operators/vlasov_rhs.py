"""Vlasov RHS layer for the functional runtime."""

from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Any

import numpy as np
from scipy import sparse

from ..types import FieldState, SimulationState, SpeciesState, StateDerivative, StaticContext


def centered_vp_derivative(distribution: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    f = np.asarray(distribution, dtype=np.float64)
    vp = np.asarray(vp, dtype=np.float64)
    if vp.size < 5:
        raise ValueError("fourth-order vp derivative requires at least 5 points")
    dv = float(vp[1] - vp[0])
    padded = np.pad(f, ((0, 0), (2, 2), (0, 0)), mode="constant")
    out = (
        -padded[:, 4:, :] / 12.0
        + 2.0 * padded[:, 3:-1, :] / 3.0
        - 2.0 * padded[:, 1:-3, :] / 3.0
        + padded[:, :-4, :] / 12.0
    ) / dv
    return out


def compute_vlasov_dynamic_rhs(
    state: SimulationState,
    context: StaticContext,
    *,
    e_parallel: np.ndarray | None = None,
) -> tuple[SpeciesState, ...]:
    """Compute the explicit-induction Vlasov RHS term."""

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    epar = (
        np.zeros(n_mesh, dtype=np.float64)
        if e_parallel is None
        else np.asarray(e_parallel, dtype=np.float64)
    )
    if epar.shape != (n_mesh,):
        raise ValueError(f"e_parallel shape {epar.shape} does not match ({n_mesh},)")
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    species_by_name = {species.name: species for species in context.run.species}
    rhs: list[SpeciesState] = []
    for item in state.species:
        species = species_by_name[item.name]
        prefac_norm = float(species.charge) / np.sqrt(
            2.0 * float(species.mass) * float(species.temp_scaling)
        )
        dfdvp = centered_vp_derivative(item.distribution, context.velocity.vp)
        rhs.append(
            SpeciesState(
                name=item.name,
                distribution=(
                    prefac_norm
                    * epar[:, None, None]
                    * dfdvp
                    * is_compute[:, None, None]
                ),
            )
        )
    return tuple(rhs)


def compute_vlasov_static_rhs(
    state: SimulationState,
    context: StaticContext,
) -> tuple[SpeciesState, ...]:
    """Compute the GENEX structured-grid static Vlasov RHS for one plane.

    The implementation mirrors ``op_rhs_vlasov_eq_static_cpu_s`` for the
    non-BSG path.  The current functional runtime stores a single phi plane;
    PARALLAX map matrices are still applied to that plane, which is exact for
    the axisymmetric initialization state and provides the correct audit
    boundary for the static operator.
    """

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    cache = _static_operator_cache(context, n_mesh)
    maps = cache["maps"]
    y_prefac = cache["y_prefac"]
    neighbor = cache["neighbor"]
    masks = context.metadata.get("mesh_masks", {})
    is_compute = np.asarray(masks.get("is_compute", np.ones(n_mesh)), dtype=np.float64)
    buf_zone = np.asarray(masks.get("buf_zone", np.zeros(n_mesh)), dtype=np.int32)

    fields = context.equilibrium.fields
    geom = context.equilibrium.derived_geometry
    abs_b = np.asarray(fields["absB"], dtype=np.float64)
    curl_normb_y = np.asarray(geom["curl_normb_y"], dtype=np.float64)
    inv_g = np.asarray(geom["inv_g"], dtype=np.float64)
    gyx = np.asarray(fields["normb_R"], dtype=np.float64)
    gyz = np.asarray(fields["normb_Z"], dtype=np.float64)
    dabs_bdx = np.asarray(geom["dabsBdx"], dtype=np.float64)
    dabs_bdy = np.asarray(geom["dabsBdy"], dtype=np.float64)
    dabs_bdz = np.asarray(geom["dabsBdz"], dtype=np.float64)
    dgyxdy_over_g = np.asarray(geom["dgyxdy_over_g"], dtype=np.float64)
    dgyzdy_over_g = np.asarray(geom["dgyzdy_over_g"], dtype=np.float64)
    dgyxdz_over_g = np.asarray(geom["dgyxdz_over_g"], dtype=np.float64)
    dgyzdx_over_g = np.asarray(geom["dgyzdx_over_g"], dtype=np.float64)

    run = context.run
    scheme = run.numerical_scheme
    delta_rz = float(run.mesh.spacing_rz)
    prefac_arakawa = 1.0 / (12.0 * delta_rz * delta_rz)
    prefac_cd_xz = 1.0 / delta_rz
    prefac_cd_vp = 1.0 / float(context.velocity.vp[1] - context.velocity.vp[0])
    prefac_buffer = np.zeros(n_mesh, dtype=np.float64)
    prefac_buffer[np.isin(buf_zone, [1, 2, 4])] = float(scheme.buf_zone_strength)
    prefac_buffer[buf_zone == 3] = float(scheme.buf_zone_strength_axis)

    phi = np.asarray(state.fields.phi, dtype=np.float64)
    apar = np.asarray(state.fields.apar, dtype=np.float64)
    bpar = np.asarray(state.fields.bpar, dtype=np.float64)
    dphidx, dphidz = _xz_first_derivatives(phi, neighbor, prefac_cd_xz)
    dadx, dadz = _xz_first_derivatives(apar, neighbor, prefac_cd_xz)
    dbpdx, dbpdz = _xz_first_derivatives(bpar, neighbor, prefac_cd_xz)
    prefac_h2 = (
        (float(run.normalization.rho_ref) / float(run.normalization.l_ref)) ** 2.0
        if run.gyrokinetic_system.with_nlin_polarization
        else 0.0
    )
    dphidx_h2, dphidz_h2 = _xz_second_order_derivatives(phi, neighbor, prefac_cd_xz)
    h2 = -prefac_h2 * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
        2.0 * abs_b * abs_b
    )
    dh2dx, dh2dz = _xz_first_derivatives(h2, neighbor, prefac_cd_xz)

    phi_y = _y_stencils(phi, maps)
    apar_y = _y_stencils(apar, maps)
    bpar_y = _y_stencils(bpar, maps)
    h2_y = _y_stencils(h2, maps)
    dphidy = _y_first(phi, phi_y, y_prefac)
    dady = _y_first(apar, apar_y, y_prefac)
    dbpdy = _y_first(bpar, bpar_y, y_prefac)
    dh2dy = _y_first(h2, h2_y, y_prefac)

    species_by_name = {species.name: species for species in run.species}
    vp_grid = np.asarray(context.velocity.vp, dtype=np.float64)
    mu_grid = np.asarray(context.velocity.mu, dtype=np.float64)
    rhs: list[SpeciesState] = []
    for item in state.species:
        species = species_by_name[item.name]
        mass = float(species.mass)
        charge = float(species.charge)
        temp_scaling = float(species.temp_scaling)
        prefac_bpar = temp_scaling if run.gyrokinetic_system.with_bpar else 0.0
        prefac_bps = (
            np.sqrt(2.0 * mass * temp_scaling)
            * float(run.normalization.rho_ref)
            / (charge * float(run.normalization.l_ref))
        )
        prefac_orth = float(run.normalization.rho_ref) / (
            float(run.normalization.l_ref) * charge
        )
        prefac_par = 1.0 / np.sqrt(2.0 * mass * temp_scaling)
        if run.gyrokinetic_system.with_em_flutter:
            prefac_flutter_xyz = np.sqrt(2.0 * temp_scaling / mass) * charge
            prefac_flutter_vp = (
                float(run.normalization.rho_ref)
                / float(run.normalization.l_ref)
                / np.sqrt(2.0 * mass * temp_scaling)
            )
        else:
            prefac_flutter_xyz = 0.0
            prefac_flutter_vp = 0.0

        f = np.asarray(item.distribution, dtype=np.float64)
        out = np.zeros_like(f, dtype=np.float64)
        n_vp = int(vp_grid.size)
        n_mu = int(mu_grid.size)
        f_flat = f.reshape(n_mesh, n_vp * n_mu)
        f_y_flat = _y_stencils(f_flat, maps)
        dfdy_flat = _y_first(f_flat, f_y_flat, y_prefac)
        hyp_y_flat = _y_hyper(f_flat, f_y_flat, y_prefac)
        dfdx_flat, dfdz_flat, hyp_xz_flat, dif_xz_flat = _xz_distribution_stencils(
            f_flat,
            neighbor,
            prefac_cd_xz,
            float(scheme.hyp_xz),
            prefac_buffer[:, None],
        )
        dfdvp_all, hyp_vp_all = _vp_terms_all(f, prefac_cd_vp, float(scheme.hyp_vp))
        for m_index, mu_value in enumerate(mu_grid):
            grad_h_x = (
                temp_scaling * mu_value * dabs_bdx
                + charge * dphidx
                + mass * dh2dx
                + prefac_bpar * mu_value * dbpdx
            )
            grad_h_y = (
                temp_scaling * mu_value * dabs_bdy
                + charge * dphidy
                + mass * dh2dy
                + prefac_bpar * mu_value * dbpdy
            )
            grad_h_z = (
                temp_scaling * mu_value * dabs_bdz
                + charge * dphidz
                + mass * dh2dz
                + prefac_bpar * mu_value * dbpdz
            )
            flat_indices = m_index + n_mu * np.arange(n_vp)
            f_mu = f[:, :, m_index]
            dfdy = dfdy_flat[:, flat_indices]
            hyp_y = hyp_y_flat[:, flat_indices]
            dfdx = dfdx_flat[:, flat_indices]
            dfdz = dfdz_flat[:, flat_indices]
            hyp_xz = hyp_xz_flat[:, flat_indices]
            dif_xz = dif_xz_flat[:, flat_indices]
            dfdvp = dfdvp_all[:, :, m_index]
            hyp_vp = hyp_vp_all[:, :, m_index]
            vp_row = vp_grid[None, :]

            zeta_base = (
                charge * phi[:, None]
                + prefac_bpar * mu_value * bpar[:, None]
                - prefac_flutter_xyz * apar[:, None] * vp_row
                + mass * h2[:, None]
            )
            grad_h_y_flutter = grad_h_y[:, None] - prefac_flutter_xyz * dady[:, None] * vp_row
            pb = prefac_arakawa * _arakawa(zeta_base, f_mu, neighbor)
            pb = pb - dfdz * (
                -mu_value * temp_scaling * dabs_bdx[:, None]
                + gyx[:, None] * grad_h_y_flutter
            )
            pb = pb - dfdx * (
                mu_value * temp_scaling * dabs_bdz[:, None]
                - gyz[:, None] * grad_h_y_flutter
            )
            pb = pb - dfdy * (
                -gyx[:, None] * (grad_h_z[:, None] - prefac_flutter_xyz * dadz[:, None] * vp_row)
                + gyz[:, None] * (grad_h_x[:, None] - prefac_flutter_xyz * dadx[:, None] * vp_row)
            )
            bx_adv = pb * inv_g[:, None] * prefac_orth

            bs_adv = -2.0 * prefac_par * abs_b[:, None] * dfdy * vp_row
            bs_adv = bs_adv + 2.0 * prefac_orth * vp_row * vp_row * (
                -dgyzdy_over_g[:, None] * dfdx
                + (dgyzdx_over_g - dgyxdz_over_g)[:, None] * dfdy
                + dgyxdy_over_g[:, None] * dfdz
            )
            bs_adv = bs_adv * temp_scaling

            curvature_grad = (
                -dgyzdy_over_g * grad_h_x
                + (dgyzdx_over_g - dgyxdz_over_g) * grad_h_y
                + dgyxdy_over_g * grad_h_z
            )
            flutter_grad = (
                grad_h_x * (dadz - gyz * dady)
                + grad_h_z * (gyx * dady - dadx)
                + grad_h_y * (gyz * dadx - gyx * dadz)
            )
            vp_adv = prefac_par * abs_b[:, None] * grad_h_y[:, None] * dfdvp
            vp_adv = vp_adv - prefac_orth * curvature_grad[:, None] * vp_row * dfdvp
            vp_adv = vp_adv - prefac_flutter_vp * inv_g[:, None] * flutter_grad[:, None] * dfdvp

            bps = abs_b[:, None] + prefac_bps * curl_normb_y[:, None] * vp_row
            out[:, :, m_index] = (
                (bs_adv + bx_adv + vp_adv) / bps
                + hyp_xz
                + hyp_vp
                + hyp_y
                + dif_xz
            ) * is_compute[:, None]
        rhs.append(SpeciesState(name=item.name, distribution=out))
    return tuple(rhs)


def compute_vlasov_static_rhs_jax(
    state: SimulationState,
    context: StaticContext,
) -> tuple[SpeciesState, ...]:
    """Compute the static Vlasov RHS with a JAX/XLA-compiled species kernel."""

    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import sparse as jsparse
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("JAX is required for compute_vlasov_static_rhs_jax") from exc
    if not jax.config.x64_enabled:
        jax.config.update("jax_enable_x64", True)

    n_mesh = int(context.equilibrium.mesh_plane.r.size)
    cache = _jax_static_operator_cache(context, n_mesh, jnp, jsparse)
    arrays = cache["arrays"]
    prefactors = cache["prefactors"]

    phi = jnp.asarray(state.fields.phi, dtype=jnp.float64)
    apar = jnp.asarray(state.fields.apar, dtype=jnp.float64)
    bpar = jnp.asarray(state.fields.bpar, dtype=jnp.float64)
    f_stack = jnp.stack(
        [jnp.asarray(item.distribution, dtype=jnp.float64) for item in state.species],
        axis=0,
    )
    species_params = jnp.stack(
        [cache["species_params_by_name"][item.name] for item in state.species],
        axis=0,
    )
    out_stack = cache["stack_kernel"](f_stack, phi, apar, bpar, species_params, arrays, prefactors)
    out_np = np.asarray(out_stack)
    return tuple(
        SpeciesState(name=item.name, distribution=out_np[index])
        for index, item in enumerate(state.species)
    )


def compute_vlasov_rhs(
    state: SimulationState,
    context: StaticContext,
    *,
    e_parallel: np.ndarray | None = None,
) -> StateDerivative:
    """Compute the current static plus dynamic Vlasov RHS layer."""

    static = compute_vlasov_static_rhs(state, context)
    dynamic = compute_vlasov_dynamic_rhs(state, context, e_parallel=e_parallel)
    species = tuple(
        SpeciesState(
            name=s_item.name,
            distribution=s_item.distribution + d_item.distribution,
        )
        for s_item, d_item in zip(static, dynamic, strict=True)
    )
    zero_fields = FieldState(
        phi=np.zeros_like(state.fields.phi),
        apar=np.zeros_like(state.fields.apar),
        bpar=np.zeros_like(state.fields.bpar),
    )
    return StateDerivative(
        fields=zero_fields,
        species=species,
        metadata={
            "schema": "genejax.refactor.runtime.vlasov_rhs.v2",
            "static_terms": "op_rhs_vlasov_eq_static_cpu_s.structured_grid",
            "dynamic_induction": "op_rhs_vlasov_eq_dynamic_cpu_s",
            "e_parallel_supplied": e_parallel is not None,
        },
    )


def _neighbor_accessor(context: StaticContext) -> dict[tuple[int, int], np.ndarray]:
    raw = np.asarray(
        context.metadata["field_mesh"]["index_neighbor"],
        dtype=np.int64,
    )
    n_mesh = raw.shape[0]
    identity = np.arange(n_mesh, dtype=np.int64)
    out: dict[tuple[int, int], np.ndarray] = {}
    for oz in range(-2, 3):
        for ox in range(-2, 3):
            values = raw[:, oz + 2, ox + 2]
            out[(ox, oz)] = np.where(values > 0, values - 1, identity)
    return out


def _static_operator_cache(context: StaticContext, n_mesh: int) -> dict[str, object]:
    cache = context.metadata.setdefault("_vlasov_static_operator_cache", {})
    if not cache:
        cache.update(
            {
                "maps": _map_operators(context, n_mesh),
                "y_prefac": _parallel_prefactors(context),
                "neighbor": _neighbor_accessor(context),
            }
        )
    return cache


def _jax_static_operator_cache(
    context: StaticContext,
    n_mesh: int,
    jnp: Any,
    jsparse: Any,
) -> dict[str, object]:
    import jax

    cache = context.metadata.setdefault("_vlasov_static_operator_jax_cache", {})
    if cache:
        return cache

    numpy_cache = _static_operator_cache(context, n_mesh)
    neighbor_np = numpy_cache["neighbor"]
    y_prefac_np = numpy_cache["y_prefac"]
    maps_np = numpy_cache["maps"]
    masks = context.metadata.get("mesh_masks", {})
    buf_zone = np.asarray(masks.get("buf_zone", np.zeros(n_mesh)), dtype=np.int32)
    scheme = context.run.numerical_scheme
    prefac_buffer = np.zeros(n_mesh, dtype=np.float64)
    prefac_buffer[np.isin(buf_zone, [1, 2, 4])] = float(scheme.buf_zone_strength)
    prefac_buffer[buf_zone == 3] = float(scheme.buf_zone_strength_axis)

    fields = context.equilibrium.fields
    geom = context.equilibrium.derived_geometry
    arrays = {
        "neighbor": {key: jnp.asarray(value, dtype=jnp.int32) for key, value in neighbor_np.items()},
        "maps": _jax_padded_maps(maps_np, n_mesh, jnp),
        "y_prefac": {key: jnp.asarray(value, dtype=jnp.float64) for key, value in y_prefac_np.items()},
        "is_compute": jnp.asarray(
            masks.get("is_compute", np.ones(n_mesh)),
            dtype=jnp.float64,
        ),
        "abs_b": jnp.asarray(fields["absB"], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(geom["curl_normb_y"], dtype=jnp.float64),
        "inv_g": jnp.asarray(geom["inv_g"], dtype=jnp.float64),
        "gyx": jnp.asarray(fields["normb_R"], dtype=jnp.float64),
        "gyz": jnp.asarray(fields["normb_Z"], dtype=jnp.float64),
        "dabs_bdx": jnp.asarray(geom["dabsBdx"], dtype=jnp.float64),
        "dabs_bdy": jnp.asarray(geom["dabsBdy"], dtype=jnp.float64),
        "dabs_bdz": jnp.asarray(geom["dabsBdz"], dtype=jnp.float64),
        "dgyxdy_over_g": jnp.asarray(geom["dgyxdy_over_g"], dtype=jnp.float64),
        "dgyzdy_over_g": jnp.asarray(geom["dgyzdy_over_g"], dtype=jnp.float64),
        "dgyxdz_over_g": jnp.asarray(geom["dgyxdz_over_g"], dtype=jnp.float64),
        "dgyzdx_over_g": jnp.asarray(geom["dgyzdx_over_g"], dtype=jnp.float64),
        "vp": jnp.asarray(context.velocity.vp, dtype=jnp.float64),
        "mu": jnp.asarray(context.velocity.mu, dtype=jnp.float64),
        "prefac_buffer": jnp.asarray(prefac_buffer, dtype=jnp.float64),
    }
    prefactors = {
        "prefac_arakawa": jnp.asarray(
            1.0 / (12.0 * float(context.run.mesh.spacing_rz) * float(context.run.mesh.spacing_rz)),
            dtype=jnp.float64,
        ),
        "prefac_cd_xz": jnp.asarray(1.0 / float(context.run.mesh.spacing_rz), dtype=jnp.float64),
        "prefac_cd_vp": jnp.asarray(
            1.0 / float(context.velocity.vp[1] - context.velocity.vp[0]),
            dtype=jnp.float64,
        ),
        "prefac_h2": jnp.asarray(
            (float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)) ** 2.0
            if context.run.gyrokinetic_system.with_nlin_polarization
            else 0.0,
            dtype=jnp.float64,
        ),
        "prefac_hyp_xz": jnp.asarray(float(scheme.hyp_xz), dtype=jnp.float64),
        "prefac_hyp_vp": jnp.asarray(float(scheme.hyp_vp), dtype=jnp.float64),
        "rho_over_l": jnp.asarray(
            float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref),
            dtype=jnp.float64,
        ),
    }
    species_params_by_name = {
        species.name: jnp.asarray(
            [
                float(species.mass),
                float(species.charge),
                float(species.temp_scaling),
                float(
                    species.temp_scaling
                    if context.run.gyrokinetic_system.with_bpar
                    else 0.0
                ),
                float(context.run.gyrokinetic_system.with_em_flutter),
            ],
            dtype=jnp.float64,
        )
        for species in context.run.species
    }
    with_bpar = bool(context.run.gyrokinetic_system.with_bpar)
    with_em_flutter = bool(context.run.gyrokinetic_system.with_em_flutter)
    with_nlin_polarization = bool(context.run.gyrokinetic_system.with_nlin_polarization)
    with_hyp_y = float(scheme.hyp_y) != 0.0
    with_hyp_xz = float(scheme.hyp_xz) != 0.0
    with_hyp_vp = float(scheme.hyp_vp) != 0.0
    with_buffer_diffusion = bool(np.any(prefac_buffer != 0.0))

    def stack_kernel(f_stack, phi, apar, bpar, species_params_stack, arrays, prefactors):
        return _jax_static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
        )

    def stack_kernel_with_vp_terms(
        f_stack,
        phi,
        apar,
        bpar,
        dfdvp_stack,
        hyp_vp_stack,
        species_params_stack,
        arrays,
        prefactors,
    ):
        return _jax_static_stack_kernel(
            f_stack,
            phi,
            apar,
            bpar,
            species_params_stack,
            arrays,
            prefactors,
            dfdvp_stack=dfdvp_stack,
            hyp_vp_stack=hyp_vp_stack,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_nlin_polarization=with_nlin_polarization,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
        )

    cache.update(
        {
            "arrays": arrays,
            "prefactors": prefactors,
            "species_params_by_name": species_params_by_name,
            "stack_kernel": jax.jit(stack_kernel),
            "stack_kernel_with_vp_terms": jax.jit(stack_kernel_with_vp_terms),
        }
    )
    return cache


def _xz_first_derivatives(
    values: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
    prefac: float,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    d_dx = prefac * (
        -arr[neighbor[(2, 0)]] / 12.0
        + 2.0 * arr[neighbor[(1, 0)]] / 3.0
        - 2.0 * arr[neighbor[(-1, 0)]] / 3.0
        + arr[neighbor[(-2, 0)]] / 12.0
    )
    d_dz = prefac * (
        -arr[neighbor[(0, 2)]] / 12.0
        + 2.0 * arr[neighbor[(0, 1)]] / 3.0
        - 2.0 * arr[neighbor[(0, -1)]] / 3.0
        + arr[neighbor[(0, -2)]] / 12.0
    )
    return d_dx, d_dz


def _xz_second_order_derivatives(
    values: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
    prefac: float,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    d_dx = 0.5 * prefac * (arr[neighbor[(1, 0)]] - arr[neighbor[(-1, 0)]])
    d_dz = 0.5 * prefac * (arr[neighbor[(0, 1)]] - arr[neighbor[(0, -1)]])
    return d_dx, d_dz


def _xz_hyper(
    values: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
    prefac_hyp_xz: float,
) -> np.ndarray:
    f = np.asarray(values, dtype=np.float64)
    hyp_x = (
        f[neighbor[(-2, 0)]]
        - 8.0 * f[neighbor[(-1, 0)]]
        + 2.0 * f[neighbor[(-1, 1)]]
        + 20.0 * f
        + 2.0 * f[neighbor[(1, -1)]]
        - 8.0 * f[neighbor[(1, 0)]]
        + f[neighbor[(2, 0)]]
    )
    hyp_z = (
        f[neighbor[(0, -2)]]
        - 8.0 * f[neighbor[(0, -1)]]
        + 2.0 * f[neighbor[(-1, -1)]]
        + 2.0 * f[neighbor[(1, 1)]]
        - 8.0 * f[neighbor[(0, 1)]]
        + f[neighbor[(0, 2)]]
    )
    return -prefac_hyp_xz * (hyp_x + hyp_z)


def _xz_buffer_diffusion(
    values: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
    prefac_buffer: np.ndarray,
) -> np.ndarray:
    f = np.asarray(values, dtype=np.float64)
    return prefac_buffer * (
        f[neighbor[(-1, 0)]]
        + f[neighbor[(1, 0)]]
        + f[neighbor[(0, -1)]]
        + f[neighbor[(0, 1)]]
        - 4.0 * f
    )


def _xz_distribution_stencils(
    values: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
    prefac_cd_xz: float,
    prefac_hyp_xz: float,
    prefac_buffer: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = np.asarray(values, dtype=np.float64)
    f_xm2 = f[neighbor[(-2, 0)]]
    f_xm1 = f[neighbor[(-1, 0)]]
    f_xp1 = f[neighbor[(1, 0)]]
    f_xp2 = f[neighbor[(2, 0)]]
    f_zm2 = f[neighbor[(0, -2)]]
    f_zm1 = f[neighbor[(0, -1)]]
    f_zp1 = f[neighbor[(0, 1)]]
    f_zp2 = f[neighbor[(0, 2)]]

    d_dx = prefac_cd_xz * (
        -f_xp2 / 12.0 + 2.0 * f_xp1 / 3.0 - 2.0 * f_xm1 / 3.0 + f_xm2 / 12.0
    )
    d_dz = prefac_cd_xz * (
        -f_zp2 / 12.0 + 2.0 * f_zp1 / 3.0 - 2.0 * f_zm1 / 3.0 + f_zm2 / 12.0
    )

    hyp_x = (
        f_xm2
        - 8.0 * f_xm1
        + 2.0 * f[neighbor[(-1, 1)]]
        + 20.0 * f
        + 2.0 * f[neighbor[(1, -1)]]
        - 8.0 * f_xp1
        + f_xp2
    )
    hyp_z = (
        f_zm2
        - 8.0 * f_zm1
        + 2.0 * f[neighbor[(-1, -1)]]
        + 2.0 * f[neighbor[(1, 1)]]
        - 8.0 * f_zp1
        + f_zp2
    )
    hyp_xz = -prefac_hyp_xz * (hyp_x + hyp_z)
    dif_xz = prefac_buffer * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f)
    return d_dx, d_dz, hyp_xz, dif_xz


def _vp_terms(
    distribution: np.ndarray,
    l_index: int,
    m_index: int,
    prefac_cd_vp: float,
    prefac_hyp_vp: float,
) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(distribution, dtype=np.float64)
    padded = np.pad(f[:, :, m_index], ((0, 0), (2, 2)), mode="constant")
    center = l_index + 2
    dfdvp = prefac_cd_vp * (
        -padded[:, center + 2] / 12.0
        + 2.0 * padded[:, center + 1] / 3.0
        - 2.0 * padded[:, center - 1] / 3.0
        + padded[:, center - 2] / 12.0
    )
    hyp_vp = -prefac_hyp_vp * (
        padded[:, center - 2]
        - 4.0 * padded[:, center - 1]
        + 6.0 * padded[:, center]
        - 4.0 * padded[:, center + 1]
        + padded[:, center + 2]
    )
    return dfdvp, hyp_vp


def _vp_terms_all(
    distribution: np.ndarray,
    prefac_cd_vp: float,
    prefac_hyp_vp: float,
) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(distribution, dtype=np.float64)
    padded = np.pad(f, ((0, 0), (2, 2), (0, 0)), mode="constant")
    dfdvp = prefac_cd_vp * (
        -padded[:, 4:, :] / 12.0
        + 2.0 * padded[:, 3:-1, :] / 3.0
        - 2.0 * padded[:, 1:-3, :] / 3.0
        + padded[:, :-4, :] / 12.0
    )
    hyp_vp = -prefac_hyp_vp * (
        padded[:, :-4, :]
        - 4.0 * padded[:, 1:-3, :]
        + 6.0 * padded[:, 2:-2, :]
        - 4.0 * padded[:, 3:-1, :]
        + padded[:, 4:, :]
    )
    return dfdvp, hyp_vp


def _arakawa(
    zeta_base: np.ndarray,
    psi_base: np.ndarray,
    neighbor: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    z = {(ox, oz): zeta_base[neighbor[(ox, oz)]] for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    p = {(ox, oz): psi_base[neighbor[(ox, oz)]] for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    jplusplus = (z[(1, 0)] - z[(-1, 0)]) * (p[(0, 1)] - p[(0, -1)]) - (
        z[(0, 1)] - z[(0, -1)]
    ) * (p[(1, 0)] - p[(-1, 0)])
    jpluscross = (
        z[(1, 0)] * (p[(1, 1)] - p[(1, -1)])
        - z[(-1, 0)] * (p[(-1, 1)] - p[(-1, -1)])
        - z[(0, 1)] * (p[(1, 1)] - p[(-1, 1)])
        + z[(0, -1)] * (p[(1, -1)] - p[(-1, -1)])
    )
    jcrossplus = (
        z[(1, 1)] * (p[(0, 1)] - p[(1, 0)])
        - z[(-1, -1)] * (p[(-1, 0)] - p[(0, -1)])
        - z[(-1, 1)] * (p[(0, 1)] - p[(-1, 0)])
        + z[(1, -1)] * (p[(1, 0)] - p[(0, -1)])
    )
    return jplusplus + jpluscross + jcrossplus


def _map_operators(context: StaticContext, n_mesh: int) -> dict[str, sparse.csr_matrix]:
    return {
        "mm": _csr_matrix(context.equilibrium.map_matrices["map_negative2_plane001"], n_mesh),
        "m": _csr_matrix(context.equilibrium.map_matrices["map_negative1_plane001"], n_mesh),
        "p": _csr_matrix(context.equilibrium.map_matrices["map_positive1_plane001"], n_mesh),
        "pp": _csr_matrix(context.equilibrium.map_matrices["map_positive2_plane001"], n_mesh),
    }


def _csr_matrix(csr: dict[str, np.ndarray], n_mesh: int) -> sparse.csr_matrix:
    indptr = np.asarray(csr["i"], dtype=np.int64) - 1
    indices = np.asarray(csr["j"], dtype=np.int64) - 1
    data = np.asarray(csr["val"], dtype=np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_mesh, n_mesh))


def _jax_padded_maps(maps: dict[str, sparse.csr_matrix], n_mesh: int, jnp: Any) -> dict[str, dict[str, Any]]:
    """Convert fixed PARALLAX map matrices to padded row gathers for JAX."""

    max_nnz = max(int(np.diff(matrix.indptr).max(initial=0)) for matrix in maps.values())
    result = {}
    for name, matrix in maps.items():
        csr = matrix.tocsr()
        indices = np.zeros((n_mesh, max_nnz), dtype=np.int32)
        data = np.zeros((n_mesh, max_nnz), dtype=np.float64)
        for row in range(n_mesh):
            start = int(csr.indptr[row])
            end = int(csr.indptr[row + 1])
            width = end - start
            if width == 0:
                continue
            indices[row, :width] = csr.indices[start:end]
            data[row, :width] = csr.data[start:end]
        result[name] = {
            "indices": jnp.asarray(indices, dtype=jnp.int32),
            "data": jnp.asarray(data, dtype=jnp.float64),
        }
    return result


def _y_stencils(
    values: np.ndarray,
    maps: dict[str, sparse.csr_matrix],
) -> dict[str, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mm": np.asarray(maps["mm"] @ arr, dtype=np.float64),
        "m": np.asarray(maps["m"] @ arr, dtype=np.float64),
        "p": np.asarray(maps["p"] @ arr, dtype=np.float64),
        "pp": np.asarray(maps["pp"] @ arr, dtype=np.float64),
    }


def _y_first(
    center: np.ndarray,
    mapped: dict[str, np.ndarray],
    prefac: dict[str, np.ndarray],
) -> np.ndarray:
    p = _y_prefac_for(center, prefac)
    return (
        p["cd_mm"] * mapped["mm"]
        + p["cd_m"] * mapped["m"]
        + p["cd_o"] * center
        + p["cd_p"] * mapped["p"]
        + p["cd_pp"] * mapped["pp"]
    )


def _y_hyper(
    center: np.ndarray,
    mapped: dict[str, np.ndarray],
    prefac: dict[str, np.ndarray],
) -> np.ndarray:
    p = _y_prefac_for(center, prefac)
    return -(
        p["hyp_mm"] * mapped["mm"]
        + p["hyp_m"] * mapped["m"]
        + p["hyp_o"] * center
        + p["hyp_p"] * mapped["p"]
        + p["hyp_pp"] * mapped["pp"]
    )


def _y_prefac_for(values: np.ndarray, prefac: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if np.asarray(values).ndim == 1:
        return prefac
    return {key: value[:, None] for key, value in prefac.items()}


def _jax_prepare_field_terms(
    phi,
    apar,
    bpar,
    arrays,
    prefactors,
    *,
    with_bpar: bool,
    with_nlin_polarization: bool,
):
    import jax.numpy as jnp

    dphidx, dphidz = _jax_xz_first_derivatives(phi, arrays["neighbor"], prefactors["prefac_cd_xz"])
    dadx, dadz = _jax_xz_first_derivatives(apar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    if with_bpar:
        dbpdx, dbpdz = _jax_xz_first_derivatives(bpar, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        dbpdx = jnp.zeros_like(phi)
        dbpdz = jnp.zeros_like(phi)
    if with_nlin_polarization:
        dphidx_h2, dphidz_h2 = _jax_xz_second_order_derivatives(
            phi,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
        )
        h2 = -prefactors["prefac_h2"] * (dphidx_h2 * dphidx_h2 + dphidz_h2 * dphidz_h2) / (
            2.0 * arrays["abs_b"] * arrays["abs_b"]
        )
        dh2dx, dh2dz = _jax_xz_first_derivatives(h2, arrays["neighbor"], prefactors["prefac_cd_xz"])
    else:
        h2 = jnp.zeros_like(phi)
        dh2dx = jnp.zeros_like(phi)
        dh2dz = jnp.zeros_like(phi)
    phi_y = _jax_y_stencils(phi, arrays["maps"])
    apar_y = _jax_y_stencils(apar, arrays["maps"])
    if with_bpar:
        bpar_y = _jax_y_stencils(bpar, arrays["maps"])
    if with_nlin_polarization:
        h2_y = _jax_y_stencils(h2, arrays["maps"])
    return {
        "dphidx": dphidx,
        "dphidz": dphidz,
        "dadx": dadx,
        "dadz": dadz,
        "dbpdx": dbpdx,
        "dbpdz": dbpdz,
        "h2": h2,
        "dh2dx": dh2dx,
        "dh2dz": dh2dz,
        "dphidy": _jax_y_first(phi, phi_y, arrays["y_prefac"]),
        "dady": _jax_y_first(apar, apar_y, arrays["y_prefac"]),
        "dbpdy": _jax_y_first(bpar, bpar_y, arrays["y_prefac"]) if with_bpar else jnp.zeros_like(phi),
        "dh2dy": _jax_y_first(h2, h2_y, arrays["y_prefac"]) if with_nlin_polarization else jnp.zeros_like(phi),
    }


def _jax_static_stack_kernel(
    f_stack,
    phi,
    apar,
    bpar,
    species_params_stack,
    arrays,
    prefactors,
    *,
    dfdvp_stack=None,
    hyp_vp_stack=None,
    with_bpar: bool,
    with_em_flutter: bool,
    with_nlin_polarization: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
):
    import jax

    field_terms = _jax_prepare_field_terms(
        phi,
        apar,
        bpar,
        arrays,
        prefactors,
        with_bpar=with_bpar,
        with_nlin_polarization=with_nlin_polarization,
    )

    use_external_vp_terms = dfdvp_stack is not None and hyp_vp_stack is not None

    def species_body(f, species_params, dfdvp, hyp_vp):
        return _jax_static_species_kernel(
            f,
            phi,
            apar,
            bpar,
            field_terms,
            species_params,
            arrays,
            prefactors,
            dfdvp_all=dfdvp,
            hyp_vp_all=hyp_vp,
            use_external_vp_terms=use_external_vp_terms,
            with_bpar=with_bpar,
            with_em_flutter=with_em_flutter,
            with_hyp_y=with_hyp_y,
            with_hyp_xz=with_hyp_xz,
            with_hyp_vp=with_hyp_vp,
            with_buffer_diffusion=with_buffer_diffusion,
        )

    if not use_external_vp_terms:
        dfdvp_stack = f_stack
        hyp_vp_stack = f_stack
    return jax.vmap(species_body, in_axes=(0, 0, 0, 0))(
        f_stack,
        species_params_stack,
        dfdvp_stack,
        hyp_vp_stack,
    )


def _jax_static_species_kernel(
    f,
    phi,
    apar,
    bpar,
    field_terms,
    species_params,
    arrays,
    prefactors,
    *,
    dfdvp_all,
    hyp_vp_all,
    use_external_vp_terms: bool,
    with_bpar: bool,
    with_em_flutter: bool,
    with_hyp_y: bool,
    with_hyp_xz: bool,
    with_hyp_vp: bool,
    with_buffer_diffusion: bool,
):
    import jax
    import jax.numpy as jnp

    mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * prefactors["rho_over_l"] / charge
    prefac_orth = prefactors["rho_over_l"] / charge
    prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
    if with_em_flutter:
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        prefac_flutter_vp = with_em_flutter_param * prefactors["rho_over_l"] / jnp.sqrt(
            2.0 * mass * temp_scaling
        )
    else:
        prefac_flutter_xyz = jnp.asarray(0.0, dtype=f.dtype)
        prefac_flutter_vp = jnp.asarray(0.0, dtype=f.dtype)

    n_mesh = f.shape[0]
    n_vp = f.shape[1]
    n_mu = f.shape[2]
    f_flat = jnp.reshape(f, (n_mesh, n_vp * n_mu))
    dfdy_flat, hyp_y_flat = _jax_y_first_hyper(
        f_flat,
        arrays["maps"],
        arrays["y_prefac"],
        with_hyp_y=with_hyp_y,
    )
    if not use_external_vp_terms:
        dfdvp_all, hyp_vp_all = _jax_vp_terms_all(
            f,
            prefactors["prefac_cd_vp"],
            prefactors["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )
    vp_row = arrays["vp"][None, :]

    def mu_body(m_index):
        mu_value = arrays["mu"][m_index]
        grad_h_x = (
            temp_scaling * mu_value * arrays["dabs_bdx"]
            + charge * field_terms["dphidx"]
            + mass * field_terms["dh2dx"]
            + prefac_bpar * mu_value * field_terms["dbpdx"]
        )
        grad_h_y = (
            temp_scaling * mu_value * arrays["dabs_bdy"]
            + charge * field_terms["dphidy"]
            + mass * field_terms["dh2dy"]
            + prefac_bpar * mu_value * field_terms["dbpdy"]
        )
        grad_h_z = (
            temp_scaling * mu_value * arrays["dabs_bdz"]
            + charge * field_terms["dphidz"]
            + mass * field_terms["dh2dz"]
            + prefac_bpar * mu_value * field_terms["dbpdz"]
        )
        flat_indices = m_index + n_mu * jnp.arange(n_vp)
        f_mu = f[:, :, m_index]
        dfdy = dfdy_flat[:, flat_indices]
        hyp_y = hyp_y_flat[:, flat_indices]
        dfdx, dfdz, hyp_xz, dif_xz = _jax_xz_distribution_stencils(
            f_mu,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
            prefactors["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )
        dfdvp = dfdvp_all[:, :, m_index]
        hyp_vp = hyp_vp_all[:, :, m_index]

        zeta_base = (
            charge * phi[:, None]
            - prefac_flutter_xyz * apar[:, None] * vp_row
            + mass * field_terms["h2"][:, None]
        )
        if with_bpar:
            zeta_base = zeta_base + prefac_bpar * mu_value * bpar[:, None]
        grad_h_y_flutter = grad_h_y[:, None] - prefac_flutter_xyz * field_terms["dady"][:, None] * vp_row
        pb = prefactors["prefac_arakawa"] * _jax_arakawa(zeta_base, f_mu, arrays["neighbor"])
        pb = pb - dfdz * (
            -mu_value * temp_scaling * arrays["dabs_bdx"][:, None]
            + arrays["gyx"][:, None] * grad_h_y_flutter
        )
        pb = pb - dfdx * (
            mu_value * temp_scaling * arrays["dabs_bdz"][:, None]
            - arrays["gyz"][:, None] * grad_h_y_flutter
        )
        pb = pb - dfdy * (
            -arrays["gyx"][:, None]
            * (grad_h_z[:, None] - prefac_flutter_xyz * field_terms["dadz"][:, None] * vp_row)
            + arrays["gyz"][:, None]
            * (grad_h_x[:, None] - prefac_flutter_xyz * field_terms["dadx"][:, None] * vp_row)
        )
        bx_adv = pb * arrays["inv_g"][:, None] * prefac_orth

        bs_adv = -2.0 * prefac_par * arrays["abs_b"][:, None] * dfdy * vp_row
        bs_adv = bs_adv + 2.0 * prefac_orth * vp_row * vp_row * (
            -arrays["dgyzdy_over_g"][:, None] * dfdx
            + (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None] * dfdy
            + arrays["dgyxdy_over_g"][:, None] * dfdz
        )
        bs_adv = bs_adv * temp_scaling

        curvature_grad = (
            -arrays["dgyzdy_over_g"] * grad_h_x
            + (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"]) * grad_h_y
            + arrays["dgyxdy_over_g"] * grad_h_z
        )
        flutter_grad = (
            grad_h_x * (field_terms["dadz"] - arrays["gyz"] * field_terms["dady"])
            + grad_h_z * (arrays["gyx"] * field_terms["dady"] - field_terms["dadx"])
            + grad_h_y * (arrays["gyz"] * field_terms["dadx"] - arrays["gyx"] * field_terms["dadz"])
        )
        vp_adv = prefac_par * arrays["abs_b"][:, None] * grad_h_y[:, None] * dfdvp
        vp_adv = vp_adv - prefac_orth * curvature_grad[:, None] * vp_row * dfdvp
        vp_adv = vp_adv - prefac_flutter_vp * arrays["inv_g"][:, None] * flutter_grad[:, None] * dfdvp

        bps = arrays["abs_b"][:, None] + prefac_bps * arrays["curl_normb_y"][:, None] * vp_row
        return (
            (bs_adv + bx_adv + vp_adv) / bps
            + hyp_xz
            + hyp_vp
            + hyp_y
            + dif_xz
        ) * arrays["is_compute"][:, None]

    mu_planes = jax.vmap(mu_body)(jnp.arange(n_mu))
    return jnp.transpose(mu_planes, (1, 2, 0))


def _jax_take(values, indices):
    return values[indices]


def _jax_xz_first_derivatives(values, neighbor, prefac):
    arr = values
    d_dx = prefac * (
        -_jax_take(arr, neighbor[(2, 0)]) / 12.0
        + 2.0 * _jax_take(arr, neighbor[(1, 0)]) / 3.0
        - 2.0 * _jax_take(arr, neighbor[(-1, 0)]) / 3.0
        + _jax_take(arr, neighbor[(-2, 0)]) / 12.0
    )
    d_dz = prefac * (
        -_jax_take(arr, neighbor[(0, 2)]) / 12.0
        + 2.0 * _jax_take(arr, neighbor[(0, 1)]) / 3.0
        - 2.0 * _jax_take(arr, neighbor[(0, -1)]) / 3.0
        + _jax_take(arr, neighbor[(0, -2)]) / 12.0
    )
    return d_dx, d_dz


def _jax_xz_second_order_derivatives(values, neighbor, prefac):
    arr = values
    d_dx = 0.5 * prefac * (_jax_take(arr, neighbor[(1, 0)]) - _jax_take(arr, neighbor[(-1, 0)]))
    d_dz = 0.5 * prefac * (_jax_take(arr, neighbor[(0, 1)]) - _jax_take(arr, neighbor[(0, -1)]))
    return d_dx, d_dz


def _jax_xz_distribution_stencils(
    values,
    neighbor,
    prefac_cd_xz,
    prefac_hyp_xz,
    prefac_buffer,
    *,
    with_hyp_xz: bool,
    with_buffer_diffusion: bool,
):
    import jax.numpy as jnp

    f = values
    f_xm2 = _jax_take(f, neighbor[(-2, 0)])
    f_xm1 = _jax_take(f, neighbor[(-1, 0)])
    f_xp1 = _jax_take(f, neighbor[(1, 0)])
    f_xp2 = _jax_take(f, neighbor[(2, 0)])
    f_zm2 = _jax_take(f, neighbor[(0, -2)])
    f_zm1 = _jax_take(f, neighbor[(0, -1)])
    f_zp1 = _jax_take(f, neighbor[(0, 1)])
    f_zp2 = _jax_take(f, neighbor[(0, 2)])
    d_dx = prefac_cd_xz * (
        -f_xp2 / 12.0 + 2.0 * f_xp1 / 3.0 - 2.0 * f_xm1 / 3.0 + f_xm2 / 12.0
    )
    d_dz = prefac_cd_xz * (
        -f_zp2 / 12.0 + 2.0 * f_zp1 / 3.0 - 2.0 * f_zm1 / 3.0 + f_zm2 / 12.0
    )
    if with_hyp_xz:
        hyp_x = (
            f_xm2
            - 8.0 * f_xm1
            + 2.0 * _jax_take(f, neighbor[(-1, 1)])
            + 20.0 * f
            + 2.0 * _jax_take(f, neighbor[(1, -1)])
            - 8.0 * f_xp1
            + f_xp2
        )
        hyp_z = (
            f_zm2
            - 8.0 * f_zm1
            + 2.0 * _jax_take(f, neighbor[(-1, -1)])
            + 2.0 * _jax_take(f, neighbor[(1, 1)])
            - 8.0 * f_zp1
            + f_zp2
        )
        hyp_xz = -prefac_hyp_xz * (hyp_x + hyp_z)
    else:
        hyp_xz = jnp.zeros_like(f)
    if with_buffer_diffusion:
        dif_xz = prefac_buffer * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f)
    else:
        dif_xz = jnp.zeros_like(f)
    return d_dx, d_dz, hyp_xz, dif_xz


def _jax_xz_distribution_stencils_and_arakawa(
    zeta_base,
    values,
    neighbor,
    prefac_cd_xz,
    prefac_hyp_xz,
    prefac_buffer,
    *,
    with_hyp_xz: bool,
    with_buffer_diffusion: bool,
):
    import jax.numpy as jnp

    f = values
    f_xm2 = _jax_take(f, neighbor[(-2, 0)])
    f_xm1 = _jax_take(f, neighbor[(-1, 0)])
    f_xp1 = _jax_take(f, neighbor[(1, 0)])
    f_xp2 = _jax_take(f, neighbor[(2, 0)])
    f_zm2 = _jax_take(f, neighbor[(0, -2)])
    f_zm1 = _jax_take(f, neighbor[(0, -1)])
    f_zp1 = _jax_take(f, neighbor[(0, 1)])
    f_zp2 = _jax_take(f, neighbor[(0, 2)])
    f_m1m1 = _jax_take(f, neighbor[(-1, -1)])
    f_m1p1 = _jax_take(f, neighbor[(-1, 1)])
    f_p1m1 = _jax_take(f, neighbor[(1, -1)])
    f_p1p1 = _jax_take(f, neighbor[(1, 1)])

    d_dx = prefac_cd_xz * (
        -f_xp2 / 12.0 + 2.0 * f_xp1 / 3.0 - 2.0 * f_xm1 / 3.0 + f_xm2 / 12.0
    )
    d_dz = prefac_cd_xz * (
        -f_zp2 / 12.0 + 2.0 * f_zp1 / 3.0 - 2.0 * f_zm1 / 3.0 + f_zm2 / 12.0
    )
    if with_hyp_xz:
        hyp_x = f_xm2 - 8.0 * f_xm1 + 2.0 * f_m1p1 + 20.0 * f + 2.0 * f_p1m1 - 8.0 * f_xp1 + f_xp2
        hyp_z = f_zm2 - 8.0 * f_zm1 + 2.0 * f_m1m1 + 2.0 * f_p1p1 - 8.0 * f_zp1 + f_zp2
        hyp_xz = -prefac_hyp_xz * (hyp_x + hyp_z)
    else:
        hyp_xz = jnp.zeros_like(f)
    if with_buffer_diffusion:
        dif_xz = prefac_buffer * (f_xm1 + f_xp1 + f_zm1 + f_zp1 - 4.0 * f)
    else:
        dif_xz = jnp.zeros_like(f)

    z_xm1 = _jax_take(zeta_base, neighbor[(-1, 0)])
    z_xp1 = _jax_take(zeta_base, neighbor[(1, 0)])
    z_zm1 = _jax_take(zeta_base, neighbor[(0, -1)])
    z_zp1 = _jax_take(zeta_base, neighbor[(0, 1)])
    z_m1m1 = _jax_take(zeta_base, neighbor[(-1, -1)])
    z_m1p1 = _jax_take(zeta_base, neighbor[(-1, 1)])
    z_p1m1 = _jax_take(zeta_base, neighbor[(1, -1)])
    z_p1p1 = _jax_take(zeta_base, neighbor[(1, 1)])
    jplusplus = (z_xp1 - z_xm1) * (f_zp1 - f_zm1) - (z_zp1 - z_zm1) * (f_xp1 - f_xm1)
    jpluscross = (
        z_xp1 * (f_p1p1 - f_p1m1)
        - z_xm1 * (f_m1p1 - f_m1m1)
        - z_zp1 * (f_p1p1 - f_m1p1)
        + z_zm1 * (f_p1m1 - f_m1m1)
    )
    jcrossplus = (
        z_p1p1 * (f_zp1 - f_xp1)
        - z_m1m1 * (f_xm1 - f_zm1)
        - z_m1p1 * (f_zp1 - f_xm1)
        + z_p1m1 * (f_xp1 - f_zm1)
    )
    return jplusplus + jpluscross + jcrossplus, d_dx, d_dz, hyp_xz, dif_xz


def _jax_vp_terms_all(distribution, prefac_cd_vp, prefac_hyp_vp, *, with_hyp_vp: bool):
    import jax.numpy as jnp

    zero1 = jnp.zeros_like(distribution[:, :1, :])
    zero2 = jnp.zeros_like(distribution[:, :2, :])
    right1 = jnp.concatenate((distribution[:, 1:, :], zero1), axis=1)
    right2 = jnp.concatenate((distribution[:, 2:, :], zero2), axis=1)
    left1 = jnp.concatenate((zero1, distribution[:, :-1, :]), axis=1)
    left2 = jnp.concatenate((zero2, distribution[:, :-2, :]), axis=1)
    dfdvp = prefac_cd_vp * (
        -right2 / 12.0
        + 2.0 * right1 / 3.0
        - 2.0 * left1 / 3.0
        + left2 / 12.0
    )
    if with_hyp_vp:
        hyp_vp = -prefac_hyp_vp * (
            left2
            - 4.0 * left1
            + 6.0 * distribution
            - 4.0 * right1
            + right2
        )
    else:
        hyp_vp = jnp.zeros_like(distribution)
    return dfdvp, hyp_vp


def _jax_arakawa(zeta_base, psi_base, neighbor):
    z = {(ox, oz): _jax_take(zeta_base, neighbor[(ox, oz)]) for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    p = {(ox, oz): _jax_take(psi_base, neighbor[(ox, oz)]) for oz in (-1, 0, 1) for ox in (-1, 0, 1)}
    jplusplus = (z[(1, 0)] - z[(-1, 0)]) * (p[(0, 1)] - p[(0, -1)]) - (
        z[(0, 1)] - z[(0, -1)]
    ) * (p[(1, 0)] - p[(-1, 0)])
    jpluscross = (
        z[(1, 0)] * (p[(1, 1)] - p[(1, -1)])
        - z[(-1, 0)] * (p[(-1, 1)] - p[(-1, -1)])
        - z[(0, 1)] * (p[(1, 1)] - p[(-1, 1)])
        + z[(0, -1)] * (p[(1, -1)] - p[(-1, -1)])
    )
    jcrossplus = (
        z[(1, 1)] * (p[(0, 1)] - p[(1, 0)])
        - z[(-1, -1)] * (p[(-1, 0)] - p[(0, -1)])
        - z[(-1, 1)] * (p[(0, 1)] - p[(-1, 0)])
        + z[(1, -1)] * (p[(1, 0)] - p[(0, -1)])
    )
    return jplusplus + jpluscross + jcrossplus


def _jax_y_stencils(values, maps):
    return {
        "mm": _jax_padded_map_apply(values, maps["mm"]),
        "m": _jax_padded_map_apply(values, maps["m"]),
        "p": _jax_padded_map_apply(values, maps["p"]),
        "pp": _jax_padded_map_apply(values, maps["pp"]),
    }


def _jax_padded_map_apply(values, padded_map):
    import jax.numpy as jnp

    gathered = values[padded_map["indices"]]
    weights = padded_map["data"]
    if values.ndim == 1:
        return jnp.sum(weights * gathered, axis=1)
    return jnp.sum(weights[:, :, None] * gathered, axis=1)


def _jax_y_first_hyper(center, maps, prefac, *, with_hyp_y: bool):
    import jax.numpy as jnp

    p = _jax_y_prefac_for(center, prefac)
    if center.ndim == 1:
        out_shape = center.shape
    else:
        out_shape = center.shape
    dfdy = p["cd_o"] * center
    hyp_y = p["hyp_o"] * center if with_hyp_y else jnp.zeros(out_shape, dtype=center.dtype)
    for name, cd_key, hyp_key in (
        ("mm", "cd_mm", "hyp_mm"),
        ("m", "cd_m", "hyp_m"),
        ("p", "cd_p", "hyp_p"),
        ("pp", "cd_pp", "hyp_pp"),
    ):
        mapped = _jax_padded_map_apply(center, maps[name])
        dfdy = dfdy + p[cd_key] * mapped
        if with_hyp_y:
            hyp_y = hyp_y + p[hyp_key] * mapped
    return dfdy, -hyp_y


def _jax_y_prefac_for(values, prefac):
    if values.ndim == 1:
        return prefac
    return {key: value[:, None] for key, value in prefac.items()}


def _jax_y_first(center, mapped, prefac):
    p = _jax_y_prefac_for(center, prefac)
    return (
        p["cd_mm"] * mapped["mm"]
        + p["cd_m"] * mapped["m"]
        + p["cd_o"] * center
        + p["cd_p"] * mapped["p"]
        + p["cd_pp"] * mapped["pp"]
    )


def _jax_y_hyper(center, mapped, prefac):
    p = _jax_y_prefac_for(center, prefac)
    return -(
        p["hyp_mm"] * mapped["mm"]
        + p["hyp_m"] * mapped["m"]
        + p["hyp_o"] * center
        + p["hyp_p"] * mapped["p"]
        + p["hyp_pp"] * mapped["pp"]
    )


def _parallel_prefactors(context: StaticContext) -> dict[str, np.ndarray]:
    fll = context.equilibrium.fieldline_lengths
    y_mm = np.asarray(fll["fll_negative2"], dtype=np.float64)
    y_m = np.asarray(fll["fll_negative1"], dtype=np.float64)
    y_p = np.asarray(fll["fll_positive1"], dtype=np.float64)
    y_pp = np.asarray(fll["fll_positive2"], dtype=np.float64)
    n_mesh = y_mm.size
    coeffs_first = np.zeros((n_mesh, 5), dtype=np.float64)
    coeffs_fourth = np.zeros((n_mesh, 5), dtype=np.float64)
    is_compute = np.asarray(
        context.metadata.get("mesh_masks", {}).get("is_compute", np.ones(n_mesh)),
        dtype=np.float64,
    )
    for i in range(n_mesh):
        if is_compute[i] != 1.0:
            continue
        nodes = (-y_mm[i], -y_m[i], 0.0, y_p[i], y_pp[i])
        coeffs_first[i] = _finite_difference_weights(nodes, 1)
        coeffs_fourth[i] = _finite_difference_weights(nodes, 4)
    hyp_y = float(context.run.numerical_scheme.hyp_y)
    return {
        "cd_mm": coeffs_first[:, 0],
        "cd_m": coeffs_first[:, 1],
        "cd_o": coeffs_first[:, 2],
        "cd_p": coeffs_first[:, 3],
        "cd_pp": coeffs_first[:, 4],
        "hyp_mm": hyp_y * coeffs_fourth[:, 0],
        "hyp_m": hyp_y * coeffs_fourth[:, 1],
        "hyp_o": hyp_y * coeffs_fourth[:, 2],
        "hyp_p": hyp_y * coeffs_fourth[:, 3],
        "hyp_pp": hyp_y * coeffs_fourth[:, 4],
    }


@lru_cache(maxsize=4096)
def _finite_difference_weights(nodes: tuple[float, ...], derivative_order: int) -> np.ndarray:
    x = np.asarray(nodes, dtype=np.float64)
    a = np.vstack([x**power for power in range(x.size)])
    b = np.zeros(x.size, dtype=np.float64)
    b[derivative_order] = float(factorial(derivative_order))
    return np.linalg.solve(a, b)
