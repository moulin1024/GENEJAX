"""Build field-equation source inputs from distribution-like arrays."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs.types import MaxwellFieldInputs, OhmInputs


def build_maxwell_field_inputs(distribution, arrays) -> MaxwellFieldInputs:
    """Build Maxwell field inputs from a distribution and static arrays."""

    co_qn, b_qn, b_amps_law, b_bpar = maxwell_field_inputs_kernel(distribution, arrays)
    return MaxwellFieldInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
    )


def build_ohm_inputs(lambda_ohm, b_ohm) -> OhmInputs:
    """Wrap precomputed Ohm-law buffers in the field-input contract."""

    return OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm)


def maxwell_field_inputs_kernel(distribution, arrays):
    """Compute Maxwell-equation input buffers.

    Supported distribution shapes:

    - ``(n_phi, n_species, n_mesh, n_vp, n_mu)``
    - ``(n_phi, n_species, n_i, n_j, n_vp, n_mu)``

    The formula matches the legacy JAX ``field_inputs_kernel`` for the same
    static arrays.
    """

    jacobian = arrays["jacobian"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    charge = arrays["charge"]
    prefac_co_qn = arrays["prefac_co_qn"]
    prefac_b_amp = arrays["prefac_b_amp"]
    prefac_b_bpar = arrays["prefac_b_bpar"]
    prefac_bps = arrays["prefac_bps"]
    jac_over_b2 = jacobian / (abs_b * abs_b)

    moments = field_velocity_moments(
        distribution,
        arrays["vp"],
        arrays["mu"],
        arrays["vp_weights"],
        arrays["mu_weights"],
    )
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_mu = moments[..., 3]
    moment_vp_mu = moments[..., 4]

    if distribution.ndim == 6:
        tile_shape = distribution.shape[2:4]
        abs_b = mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        jac_over_b2 = mesh_array_to_tile(jac_over_b2, arrays, tile_shape=tile_shape)
        is_compute = mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        abs_factor = abs_b[None, None, :, :]
        curl_factor = prefac_bps[None, :, None, None] * curl_normb_y[None, None, :, :]
        species_mesh_axis = (None, slice(None), None, None)
    elif distribution.ndim == 5:
        abs_factor = abs_b[None, None, :]
        curl_factor = prefac_bps[None, :, None] * curl_normb_y[None, None, :]
        species_mesh_axis = (None, slice(None), None)
    else:
        raise ValueError(
            "distribution must have shape (n_phi, n_species, n_mesh, n_vp, n_mu) "
            "or (n_phi, n_species, n_i, n_j, n_vp, n_mu)"
        )

    density_like = abs_factor * moment_0 + curl_factor * moment_vp
    parallel_like = abs_factor * moment_vp + curl_factor * moment_vp2
    magnetic_like = abs_factor * moment_mu + curl_factor * moment_vp_mu

    co_qn = jnp.sum(prefac_co_qn[species_mesh_axis] * density_like, axis=1) * jac_over_b2[None, ...]
    b_qn = jnp.sum(charge[species_mesh_axis] * density_like, axis=1)
    b_amps_law = jnp.sum(prefac_b_amp[species_mesh_axis] * parallel_like, axis=1)
    b_bpar = jnp.sum(prefac_b_bpar[species_mesh_axis] * magnetic_like, axis=1)

    b_qn = jnp.where(is_compute[None, ...] == 1.0, b_qn, 0.0)
    b_amps_law = jnp.where(is_compute[None, ...] == 1.0, b_amps_law, 0.0)
    return co_qn, b_qn, b_amps_law, b_bpar


def field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights):
    """Return the five velocity moments required by Maxwell field inputs."""

    weights = field_moment_weights(vp, mu, vp_weights, mu_weights)
    if distribution.ndim == 6:
        return jnp.einsum("psijvl,kvl->psijk", distribution, weights, optimize=True)
    if distribution.ndim == 5:
        return jnp.einsum("psmvl,kvl->psmk", distribution, weights, optimize=True)
    raise ValueError(f"unsupported distribution rank: {distribution.ndim}")


def field_moment_weights(vp, mu, vp_weights, mu_weights):
    """Velocity quadrature weights for ``1, vp, vp^2, mu, vp*mu``."""

    velocity_weight = jnp.pi * vp_weights[:, None] * mu_weights[None, :]
    return jnp.stack(
        [
            velocity_weight,
            vp[:, None] * velocity_weight,
            (vp * vp)[:, None] * velocity_weight,
            mu[None, :] * velocity_weight,
            vp[:, None] * mu[None, :] * velocity_weight,
        ],
        axis=0,
    )


def mesh_array_to_tile(values, arrays, *, tile_shape):
    """Scatter compressed mesh values to a structured tile."""

    structured = arrays.get("structured")
    if structured is None:
        raise ValueError("structured metadata is required for structured field inputs")
    if values.ndim >= 2 and values.shape[-2:] == tuple(tile_shape):
        return values
    return jnp.zeros(tuple(tile_shape), dtype=values.dtype).at[
        structured["local_i"],
        structured["local_j"],
    ].set(values, unique_indices=True)
