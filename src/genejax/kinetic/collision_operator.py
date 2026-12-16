"""JAX BGK collision operator cache and kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from genejax.kinetic.velocity_space import (
    COLLISION_MOMENT_BASIS,
    PLANE_SPECIES_MESH_VP_MU,
    make_velocity_quadrature,
    velocity_moment_weights,
    velocity_moments,
)


def collision_cache(context: Any, jnp: Any) -> dict[str, object]:
    """Build or reuse cached JAX arrays, parameters, and jitted BGK collision kernel."""

    cache = context.metadata.setdefault("_bgk_collision_jax_cache", {})
    if cache:
        return cache

    species = context.run.species
    mass = np.asarray([float(item.mass) for item in species], dtype=np.float64)
    charge = np.asarray([float(item.charge) for item in species], dtype=np.float64)
    temp_scaling = np.asarray([float(item.temp_scaling) for item in species], dtype=np.float64)
    electron_index = next(index for index, item in enumerate(species) if float(item.charge) == -1.0)
    electron = species[electron_index]
    t_ref = float(context.run.normalization.t_ref) * float(electron.temp_scaling)
    arrays = {
        "abs_b": jnp.asarray(context.equilibrium.fields["absB"], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray(
            context.equilibrium.derived_geometry["curl_normb_y"],
            dtype=jnp.float64,
        ),
        "is_compute": jnp.asarray(
            context.metadata.get("mesh_masks", {}).get(
                "is_compute",
                np.ones(context.equilibrium.mesh_plane.r.size),
            ),
            dtype=jnp.float64,
        ),
        "vp": jnp.asarray(context.velocity.vp, dtype=jnp.float64),
        "mu": jnp.asarray(context.velocity.mu, dtype=jnp.float64),
        "vp_weights": jnp.asarray(context.velocity.vp_weights, dtype=jnp.float64),
        "mu_weights": jnp.asarray(context.velocity.mu_weights, dtype=jnp.float64),
        "mass": jnp.asarray(mass, dtype=jnp.float64),
        "charge": jnp.asarray(charge, dtype=jnp.float64),
        "temp_scaling": jnp.asarray(temp_scaling, dtype=jnp.float64),
    }
    if context.run.collisions.relx_type == "et":
        relx_type = 0
    elif context.run.collisions.relx_type == "em":
        relx_type = 1
    else:
        raise ValueError(f"unsupported BGK relx_type: {context.run.collisions.relx_type!r}")
    rho_over_l = float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref)
    coll_ref = float(context.run.normalization.coll_ref)
    arrays.update(
        {
            "prefac_bps": jnp.asarray(np.sqrt(2.0 * mass * temp_scaling) * rho_over_l / charge, dtype=jnp.float64),
            **{
                key: jnp.asarray(value, dtype=jnp.float64)
                for key, value in _bgk_pair_psolver_cache(
                    mass,
                    charge,
                    temp_scaling,
                    coll_ref=coll_ref,
                    relx_type=relx_type,
                ).items()
            },
        }
    )
    params = {
        "rho_over_l": jnp.asarray(rho_over_l, dtype=jnp.float64),
        "coll_ref": jnp.asarray(coll_ref, dtype=jnp.float64),
        "dens_floor": jnp.asarray(float(context.run.collisions.dens_floor), dtype=jnp.float64),
        "temp_floor": jnp.asarray(float(context.run.collisions.temp_floor), dtype=jnp.float64),
        "relx_type": jnp.asarray(relx_type, dtype=jnp.int32),
        "electron_index": jnp.asarray(electron_index, dtype=jnp.int32),
        "prefac_sqlambda_d": jnp.asarray(
            5.52049e-5 * t_ref / float(context.run.normalization.n_ref),
            dtype=jnp.float64,
        ),
        "prefac_sqlambda_db": jnp.asarray(7.6176e-19 / t_ref, dtype=jnp.float64),
        "prefac_sqlambda_l": jnp.asarray(2.0736e-20 / (t_ref * t_ref), dtype=jnp.float64),
    }
    cache.update(
        {
            "arrays": arrays,
            "params": params,
            "kernel": jax.jit(_jax_bgk_collision_kernel),
        }
    )
    return cache


def collision_coulomb_logarithm(distribution, arrays, params):
    """Compute the per-plane BGK Coulomb logarithm used by current RK stages."""

    moments = jax.vmap(lambda f_plane: _jax_collision_moments(f_plane, arrays, params))(distribution)
    return _jax_coulomb_logarithm(moments, params)


def _bgk_pair_psolver_cache(
    mass: np.ndarray,
    charge: np.ndarray,
    temp_scaling: np.ndarray,
    *,
    coll_ref: float,
    relx_type: int,
) -> dict[str, np.ndarray]:
    mass_alpha = mass[:, None]
    mass_beta = mass[None, :]
    charge_alpha = charge[:, None]
    charge_beta = charge[None, :]
    temp_alpha = temp_scaling[:, None]
    temp_beta = temp_scaling[None, :]
    sum_m = mass_alpha + mass_beta
    prod_m = mass_alpha * mass_beta
    prefac_full_base = coll_ref * np.sqrt(prod_m) * (charge_alpha * charge_beta) ** 2
    prefac_velpart_t = (1.0 / 3.0) * (prod_m / sum_m) / temp_alpha

    if int(relx_type) == 0:
        prefac_full_nu = prefac_full_base
        prefac_relx_u_a = mass_alpha / sum_m
        prefac_relx_u_b = mass_beta / sum_m
        prefac_relx_t_a = np.full_like(prefac_full_base, 0.5)
        prefac_relx_t_b = np.full_like(prefac_full_base, 0.5)
    else:
        prefac_full_nu = 0.5 * prefac_full_base * sum_m / mass_alpha
        prefac_relx_u_a = np.full_like(prefac_full_base, 0.5)
        prefac_relx_u_b = np.full_like(prefac_full_base, 0.5)
        prefac_relx_t_a = mass_beta / sum_m
        prefac_relx_t_b = mass_alpha / sum_m

    prefac_vth = np.sqrt(temp_scaling / mass)
    prefac_relx_u_b = prefac_relx_u_b * prefac_vth[None, :] / prefac_vth[:, None]
    prefac_relx_t_b = prefac_relx_t_b * temp_beta / temp_alpha
    return {
        "bgk_prefac_full_nu": prefac_full_nu,
        "bgk_prefac_velpart_t": prefac_velpart_t,
        "bgk_prefac_relx_u_a": prefac_relx_u_a,
        "bgk_prefac_relx_u_b": prefac_relx_u_b,
        "bgk_prefac_relx_t_a": prefac_relx_t_a,
        "bgk_prefac_relx_t_b": prefac_relx_t_b,
    }


def _jax_bgk_collision_kernel(f_stack, collog_values, arrays, params):

    moments = _jax_collision_moments(f_stack, arrays, params)
    collog = (
        _jax_coulomb_logarithm(moments, params)
        if collog_values is None
        else collog_values
    )
    return _jax_bgk_collision_kernel_from_moments(
        f_stack,
        moments,
        collog,
        arrays,
        params,
        species_offset=0,
    )


def _jax_bgk_collision_kernel_from_moments(
    f_stack,
    moments,
    collog_values,
    arrays,
    params,
    *,
    species_offset=0,
):
    """Compute BGK RHS for local alpha species using globally reduced moments."""

    collog = (
        _jax_coulomb_logarithm(moments, params)
        if collog_values is None
        else collog_values
    )
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    prefac_bps_all = arrays.get(
        "prefac_bps",
        jnp.sqrt(2.0 * mass * temp_scaling) * params["rho_over_l"] / arrays["charge"],
    )
    pair = _bgk_pair_psolvers(arrays, params)
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    n_sp = f_stack.shape[0]
    structured = f_stack.ndim == 5
    if structured:
        tile_shape = f_stack.shape[1:3]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = _mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
    field_rank = f_stack.ndim - 3
    vp_grid = vp.reshape((1,) * field_rank + (1, vp.shape[0], 1))
    mu_grid = mu.reshape((1,) * field_rank + (1, 1, mu.shape[0]))
    abs_b_grid = abs_b.reshape(abs_b.shape + (1, 1, 1))
    curl_grid = curl_normb_y.reshape(curl_normb_y.shape + (1, 1, 1))
    is_compute_grid = is_compute.reshape(is_compute.shape + (1, 1, 1))
    global_n_sp = int(mass.shape[0])
    beta_shape = (1,) * field_rank + (global_n_sp,)
    density_beta = moments[..., 0, :]
    flow_beta = moments[..., 1, :]
    temp_beta_moment = moments[..., 2, :]
    mass_beta = mass.reshape(beta_shape)
    temp_scaling_beta = temp_scaling.reshape(beta_shape)
    prefac_vth_beta = jnp.sqrt(temp_scaling / mass).reshape(beta_shape)
    collog_beta = collog[..., None]

    def species_body(f_alpha, alpha_global):
        m_alpha = mass[alpha_global]
        temp_alpha = temp_scaling[alpha_global]
        prefac_bps = prefac_bps_all[alpha_global]
        prefac_vth_alpha = jnp.sqrt(temp_alpha / m_alpha)
        prefac_full_nu = pair["full_nu"][alpha_global].reshape(beta_shape)
        prefac_velpart_t = pair["velpart_t"][alpha_global].reshape(beta_shape)
        prefac_relx_u_a = pair["relx_u_a"][alpha_global].reshape(beta_shape)
        prefac_relx_u_b = pair["relx_u_b"][alpha_global].reshape(beta_shape)
        prefac_relx_t_a = pair["relx_t_a"][alpha_global].reshape(beta_shape)
        prefac_relx_t_b = pair["relx_t_b"][alpha_global].reshape(beta_shape)

        density_alpha = moments[..., 0, alpha_global][..., None]
        flow_alpha = moments[..., 1, alpha_global][..., None]
        temp_alpha_moment = moments[..., 2, alpha_global][..., None]
        nu = (
            prefac_full_nu
            * collog_beta
            * density_beta
            * (m_alpha * temp_beta_moment * temp_scaling_beta + mass_beta * temp_alpha_moment * temp_alpha) ** (-1.5)
        )
        u_ab = prefac_relx_u_a * flow_alpha + prefac_relx_u_b * flow_beta
        t_ab = (
            prefac_relx_t_a * temp_alpha_moment
            + prefac_relx_t_b * temp_beta_moment
            + prefac_velpart_t * (flow_beta * prefac_vth_beta - flow_alpha * prefac_vth_alpha) ** 2
        )
        mfac_ab = density_alpha * (jnp.pi * t_ab) ** (-1.5)
        bps = abs_b_grid + prefac_bps * vp_grid * curl_grid
        maxw = (
            mfac_ab[..., None, None]
            * (abs_b_grid / bps)
            * jnp.exp(
                -(
                    (vp_grid - u_ab[..., None, None]) ** 2
                    + abs_b_grid * mu_grid
                )
                / t_ab[..., None, None]
            )
        )
        rhs_beta = nu[..., None, None] * (maxw - f_alpha[..., None, :, :]) * is_compute_grid
        return jnp.sum(rhs_beta, axis=field_rank)

    # Preserve alpha as a batch axis. Unrolling alpha and slicing f_stack
    # causes SPMD to exchange entire velocity distributions across species.
    # Only the small cross-species moments need to be shared.
    return jax.vmap(species_body)(
        f_stack, species_offset + jnp.arange(n_sp),
    )


def _bgk_pair_psolvers(arrays, params):
    keys = {
        "full_nu": "bgk_prefac_full_nu",
        "velpart_t": "bgk_prefac_velpart_t",
        "relx_u_a": "bgk_prefac_relx_u_a",
        "relx_u_b": "bgk_prefac_relx_u_b",
        "relx_t_a": "bgk_prefac_relx_t_a",
        "relx_t_b": "bgk_prefac_relx_t_b",
    }
    if all(key in arrays for key in keys.values()):
        return {name: arrays[key] for name, key in keys.items()}

    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    mass_alpha = mass[:, None]
    mass_beta = mass[None, :]
    charge_alpha = charge[:, None]
    charge_beta = charge[None, :]
    temp_alpha = temp_scaling[:, None]
    temp_beta = temp_scaling[None, :]
    sum_m = mass_alpha + mass_beta
    prod_m = mass_alpha * mass_beta
    prefac_full_base = params["coll_ref"] * jnp.sqrt(prod_m) * (charge_alpha * charge_beta) ** 2
    prefac_full_nu = jnp.where(
        params["relx_type"] == 0,
        prefac_full_base,
        0.5 * prefac_full_base * sum_m / mass_alpha,
    )
    prefac_velpart_t = (1.0 / 3.0) * (prod_m / sum_m) / temp_alpha
    prefac_relx_u_a = jnp.where(params["relx_type"] == 0, mass_alpha / sum_m, 0.5)
    prefac_relx_u_b = jnp.where(params["relx_type"] == 0, mass_beta / sum_m, 0.5)
    prefac_relx_t_a = jnp.where(params["relx_type"] == 0, 0.5, mass_beta / sum_m)
    prefac_relx_t_b = jnp.where(params["relx_type"] == 0, 0.5, mass_alpha / sum_m)
    prefac_vth = jnp.sqrt(temp_scaling / mass)
    prefac_relx_u_b = prefac_relx_u_b * prefac_vth[None, :] / prefac_vth[:, None]
    prefac_relx_t_b = prefac_relx_t_b * temp_beta / temp_alpha
    return {
        "full_nu": prefac_full_nu,
        "velpart_t": prefac_velpart_t,
        "relx_u_a": prefac_relx_u_a,
        "relx_u_b": prefac_relx_u_b,
        "relx_t_a": prefac_relx_t_a,
        "relx_t_b": prefac_relx_t_b,
    }


def _jax_collision_moments(f_stack, arrays, params):
    return _jax_normalize_collision_moments(
        _jax_collision_raw_moments(f_stack, arrays, params), params)


def _jax_collision_raw_moments(f_stack, arrays, params):
    """Linear density, parallel momentum and energy; safe to sum across velocity shards."""

    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    prefac_bps = arrays.get("prefac_bps", jnp.sqrt(2.0 * mass * temp_scaling) * params["rho_over_l"] / charge)
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    quadrature = make_velocity_quadrature(vp, mu, arrays["vp_weights"], arrays["mu_weights"])
    moments = _velocity_moments_layout(f_stack, quadrature, COLLISION_MOMENT_BASIS)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_vp3 = moments[..., 3]
    moment_mu = moments[..., 4]
    moment_vp_mu = moments[..., 5]
    if f_stack.ndim == 5:
        tile_shape = f_stack.shape[1:3]
        abs_b = _mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = _mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        abs_factor = abs_b[None, :, :]
        curl_factor = prefac_bps[:, None, None] * curl_normb_y[None, :, :]
    else:
        abs_factor = abs_b[None, :]
        curl_factor = prefac_bps[:, None] * curl_normb_y[None, :]
    density = abs_factor * moment_0 + curl_factor * moment_vp
    flow = abs_factor * moment_vp + curl_factor * moment_vp2
    energy = (
        abs_factor * moment_vp2
        + curl_factor * moment_vp3
        + abs_factor * (abs_factor * moment_mu + curl_factor * moment_vp_mu)
    )
    return jnp.moveaxis(jnp.stack([density, flow, energy], axis=-1), 0, -1)


def _jax_normalize_collision_moments(raw, params):
    """Normalize only after all velocity contributions have been reduced."""
    density, momentum, energy = raw[..., 0, :], raw[..., 1, :], raw[..., 2, :]
    density = jnp.maximum(density, params["dens_floor"])
    flow = momentum / density
    temperature = jnp.maximum(
        (2.0 / 3.0) * (energy / density - flow * flow),
        params["temp_floor"],
    )
    return jnp.stack([density, flow, temperature], axis=-2)


def _jax_coulomb_logarithm(moments, params):

    electron_index = params["electron_index"]
    dens = moments[..., 0, electron_index]
    temp = moments[..., 2, electron_index]
    sqlambda_d = params["prefac_sqlambda_d"] * temp / dens
    sqlambda_db = params["prefac_sqlambda_db"] / temp
    sqlambda_l = params["prefac_sqlambda_l"] / (temp * temp)
    return 0.5 * jnp.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))


def _mesh_array_to_tile(values, arrays, *, tile_shape=None):
    structured = arrays.get("structured")
    if structured is None:
        return values
    if tile_shape is None:
        tile_shape = (int(structured["shape_i"]), int(structured["shape_j"]))
    if values.ndim >= 2 and values.shape[-2:] == tuple(tile_shape):
        return values
    leading = values.shape[:-1]
    flat = values.reshape((-1, values.shape[-1]))
    tiled = jnp.zeros(
        (
            flat.shape[0],
            int(tile_shape[0]),
            int(tile_shape[1]),
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"]].set(flat, unique_indices=True)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def _velocity_moments_layout(values, quadrature, basis):
    if values.ndim == 5:
        weights = velocity_moment_weights(quadrature, basis)
        return jnp.einsum("sijvl,kvl->sijk", values, weights, optimize=True)
    return velocity_moments(values, quadrature, basis, layout=PLANE_SPECIES_MESH_VP_MU)
