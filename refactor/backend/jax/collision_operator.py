"""JAX BGK collision operator cache and kernels."""

from __future__ import annotations

from typing import Any

import numpy as np

def _jax_collision_cache(context: StaticContext, jnp: Any) -> dict[str, object]:
    import jax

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
    params = {
        "rho_over_l": jnp.asarray(
            float(context.run.normalization.rho_ref) / float(context.run.normalization.l_ref),
            dtype=jnp.float64,
        ),
        "coll_ref": jnp.asarray(float(context.run.normalization.coll_ref), dtype=jnp.float64),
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


def _jax_bgk_collision_kernel(f_stack, collog_values, arrays, params):
    import jax.numpy as jnp

    moments = _jax_collision_moments(f_stack, arrays, params)
    collog = (
        _jax_coulomb_logarithm(moments, params)
        if collog_values is None
        else collog_values
    )
    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    rho_over_l = params["rho_over_l"]
    coll_ref = params["coll_ref"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    relx_type = params["relx_type"]
    n_sp = f_stack.shape[0]
    vp_3d = vp[None, :, None]
    mu_3d = mu[None, None, :]
    abs_b_3d = abs_b[:, None, None]
    curl_3d = curl_normb_y[:, None, None]
    is_compute_3d = is_compute[:, None, None]
    outputs = []
    for alpha in range(n_sp):
        m_alpha = mass[alpha]
        q_alpha = charge[alpha]
        temp_alpha = temp_scaling[alpha]
        prefac_bps = jnp.sqrt(2.0 * m_alpha * temp_alpha) * rho_over_l / q_alpha
        rhs = jnp.zeros_like(f_stack[alpha])
        for beta in range(n_sp):
            m_beta = mass[beta]
            q_beta = charge[beta]
            temp_beta = temp_scaling[beta]
            sum_m = m_alpha + m_beta
            prod_m = m_alpha * m_beta
            prefac_full_base = coll_ref * jnp.sqrt(prod_m) * (q_alpha * q_beta) ** 2
            prefac_full_nu = jnp.where(
                relx_type == 0,
                prefac_full_base,
                0.5 * prefac_full_base * sum_m / m_alpha,
            )
            prefac_velpart_t = (1.0 / 3.0) * (prod_m / sum_m) / temp_alpha
            prefac_relx_u_a = jnp.where(relx_type == 0, m_alpha / sum_m, 0.5)
            prefac_relx_u_b = jnp.where(relx_type == 0, m_beta / sum_m, 0.5)
            prefac_relx_t_a = jnp.where(relx_type == 0, 0.5, m_beta / sum_m)
            prefac_relx_t_b = jnp.where(relx_type == 0, 0.5, m_alpha / sum_m)
            prefac_vth_alpha = jnp.sqrt(temp_alpha / m_alpha)
            prefac_vth_beta = jnp.sqrt(temp_beta / m_beta)
            prefac_relx_u_b = prefac_relx_u_b * prefac_vth_beta / prefac_vth_alpha
            prefac_relx_t_b = prefac_relx_t_b * temp_beta / temp_alpha
            nu = (
                prefac_full_nu
                * collog
                * moments[:, 0, beta]
                * (
                    m_alpha * moments[:, 2, beta] * temp_beta
                    + m_beta * moments[:, 2, alpha] * temp_alpha
                )
                ** (-1.5)
            )
            u_ab = prefac_relx_u_a * moments[:, 1, alpha] + prefac_relx_u_b * moments[:, 1, beta]
            t_ab = (
                prefac_relx_t_a * moments[:, 2, alpha]
                + prefac_relx_t_b * moments[:, 2, beta]
                + prefac_velpart_t
                * (
                    moments[:, 1, beta] * prefac_vth_beta
                    - moments[:, 1, alpha] * prefac_vth_alpha
                )
                ** 2
            )
            mfac_ab = moments[:, 0, alpha] * (jnp.pi * t_ab) ** (-1.5)
            bps = abs_b_3d + prefac_bps * vp_3d * curl_3d
            maxw = (
                mfac_ab[:, None, None]
                * (abs_b_3d / bps)
                * jnp.exp(
                    -(
                        (vp_3d - u_ab[:, None, None]) ** 2
                        + abs_b_3d * mu_3d
                    )
                    / t_ab[:, None, None]
                )
            )
            rhs = rhs + nu[:, None, None] * (maxw - f_stack[alpha]) * is_compute_3d
        outputs.append(rhs)
    return jnp.stack(outputs, axis=0)


def _jax_collision_moments(f_stack, arrays, params):
    import jax.numpy as jnp

    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * params["rho_over_l"] / charge
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    velocity_area = jnp.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
    weights = jnp.stack(
        (
            velocity_area,
            velocity_area * vp[:, None],
            velocity_area * vp[:, None] * vp[:, None],
            velocity_area * vp[:, None] * vp[:, None] * vp[:, None],
            velocity_area * mu[None, :],
            velocity_area * vp[:, None] * mu[None, :],
        ),
        axis=0,
    )
    moments = jnp.einsum("smvl,kvl->smk", f_stack, weights, optimize=True)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_vp3 = moments[..., 3]
    moment_mu = moments[..., 4]
    moment_vp_mu = moments[..., 5]
    abs_factor = abs_b[None, :]
    curl_factor = prefac_bps[:, None] * curl_normb_y[None, :]
    density = abs_factor * moment_0 + curl_factor * moment_vp
    flow = abs_factor * moment_vp + curl_factor * moment_vp2
    energy = (
        abs_factor * moment_vp2
        + curl_factor * moment_vp3
        + abs_factor * (abs_factor * moment_mu + curl_factor * moment_vp_mu)
    )
    density = jnp.maximum(density, params["dens_floor"])
    flow = flow / density
    temperature = jnp.maximum(
        (2.0 / 3.0) * (energy / density - flow * flow),
        params["temp_floor"],
    )
    return jnp.stack([density, flow, temperature], axis=1).transpose(2, 1, 0)


def _jax_coulomb_logarithm(moments, params):
    import jax.numpy as jnp

    electron_index = params["electron_index"]
    dens = moments[:, 0, electron_index]
    temp = moments[:, 2, electron_index]
    sqlambda_d = params["prefac_sqlambda_d"] * temp / dens
    sqlambda_db = params["prefac_sqlambda_db"] / temp
    sqlambda_l = params["prefac_sqlambda_l"] / (temp * temp)
    return 0.5 * jnp.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))
