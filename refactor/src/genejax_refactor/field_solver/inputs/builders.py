"""Build field-equation source inputs from distribution-like arrays."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax_refactor.field_solver.inputs.types import MaxwellFieldInputs, OhmInputs
from genejax_refactor.math_ops.layout import mesh_array_to_tile as _mesh_array_to_tile
from genejax_refactor.math_ops.quadrature import field_moment_weights as _field_moment_weights
from genejax_refactor.math_ops.quadrature import field_velocity_moments as _field_velocity_moments


def build_maxwell_field_inputs(distribution, arrays) -> MaxwellFieldInputs:
    """Build Maxwell field inputs from a distribution and static arrays."""

    return MaxwellFieldInputs(
        co_qn=_jitted_maxwell_co_qn_kernel(distribution, arrays),
        b_qn=_jitted_maxwell_b_qn_kernel(distribution, arrays),
        b_amps_law=_jitted_maxwell_b_amps_law_kernel(distribution, arrays),
        b_bpar=_jitted_maxwell_b_bpar_kernel(distribution, arrays),
    )


def build_maxwell_field_inputs_vp_streaming(distribution, arrays) -> MaxwellFieldInputs:
    """Build Maxwell inputs by streaming local ``v_parallel`` planes.

    This is intended for process-local ``v_parallel`` shards, where reducing a
    5D distribution through a single einsum can force XLA to allocate a large
    broadcast temporary.
    """

    co_qn, b_qn, b_amps_law, b_bpar = _jitted_maxwell_field_inputs_vp_streaming_kernel(distribution, arrays)
    return MaxwellFieldInputs(co_qn=co_qn, b_qn=b_qn, b_amps_law=b_amps_law, b_bpar=b_bpar)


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

    return (
        maxwell_co_qn_kernel(distribution, arrays),
        maxwell_b_qn_kernel(distribution, arrays),
        maxwell_b_amps_law_kernel(distribution, arrays),
        maxwell_b_bpar_kernel(distribution, arrays),
    )


def maxwell_co_qn_kernel(distribution, arrays):
    abs_b, curl_normb_y, jac_over_b2, _is_compute = _maxwell_mesh_factors(distribution, arrays)
    moment_weight_0, moment_weight_vp, _moment_weight_vp2, _moment_weight_mu, _moment_weight_vp_mu = (
        _field_velocity_weight_terms(
            arrays["vp"],
            arrays["mu"],
            arrays["vp_weights"],
            arrays["mu_weights"],
        )
    )
    charge_density = _reduce_species_velocity(distribution, arrays["prefac_co_qn"], moment_weight_0)
    current_density = _reduce_species_velocity(
        distribution,
        arrays["prefac_co_qn"],
        moment_weight_vp,
        species_factor=arrays["prefac_bps"],
    )
    return jac_over_b2[None, ...] * (abs_b[None, ...] * charge_density + curl_normb_y[None, ...] * current_density)


def maxwell_b_qn_kernel(distribution, arrays):
    abs_b, curl_normb_y, _jac_over_b2, is_compute = _maxwell_mesh_factors(distribution, arrays)
    moment_weight_0, moment_weight_vp, _moment_weight_vp2, _moment_weight_mu, _moment_weight_vp_mu = (
        _field_velocity_weight_terms(
            arrays["vp"],
            arrays["mu"],
            arrays["vp_weights"],
            arrays["mu_weights"],
        )
    )
    charge_density = _reduce_species_velocity(distribution, arrays["charge"], moment_weight_0)
    current_density = _reduce_species_velocity(
        distribution,
        arrays["charge"],
        moment_weight_vp,
        species_factor=arrays["prefac_bps"],
    )
    b_qn = abs_b[None, ...] * charge_density + curl_normb_y[None, ...] * current_density
    return jnp.where(is_compute[None, ...] == 1.0, b_qn, 0.0)


def maxwell_b_amps_law_kernel(distribution, arrays):
    abs_b, curl_normb_y, _jac_over_b2, is_compute = _maxwell_mesh_factors(distribution, arrays)
    _moment_weight_0, moment_weight_vp, moment_weight_vp2, _moment_weight_mu, _moment_weight_vp_mu = (
        _field_velocity_weight_terms(
            arrays["vp"],
            arrays["mu"],
            arrays["vp_weights"],
            arrays["mu_weights"],
        )
    )
    parallel_density = _reduce_species_velocity(distribution, arrays["prefac_b_amp"], moment_weight_vp)
    parallel_current_density = _reduce_species_velocity(
        distribution,
        arrays["prefac_b_amp"],
        moment_weight_vp2,
        species_factor=arrays["prefac_bps"],
    )
    b_amps_law = abs_b[None, ...] * parallel_density + curl_normb_y[None, ...] * parallel_current_density
    return jnp.where(is_compute[None, ...] == 1.0, b_amps_law, 0.0)


def maxwell_b_bpar_kernel(distribution, arrays):
    abs_b, curl_normb_y, _jac_over_b2, _is_compute = _maxwell_mesh_factors(distribution, arrays)
    _moment_weight_0, _moment_weight_vp, _moment_weight_vp2, moment_weight_mu, moment_weight_vp_mu = (
        _field_velocity_weight_terms(
            arrays["vp"],
            arrays["mu"],
            arrays["vp_weights"],
            arrays["mu_weights"],
        )
    )
    magnetic_density = _reduce_species_velocity(distribution, arrays["prefac_b_bpar"], moment_weight_mu)
    magnetic_current_density = _reduce_species_velocity(
        distribution,
        arrays["prefac_b_bpar"],
        moment_weight_vp_mu,
        species_factor=arrays["prefac_bps"],
    )
    return abs_b[None, ...] * magnetic_density + curl_normb_y[None, ...] * magnetic_current_density


def _maxwell_mesh_factors(distribution, arrays):
    jacobian = arrays["jacobian"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    jac_over_b2 = jacobian / (abs_b * abs_b)
    if distribution.ndim == 6:
        tile_shape = distribution.shape[2:4]
        abs_b = mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        jac_over_b2 = mesh_array_to_tile(jac_over_b2, arrays, tile_shape=tile_shape)
        is_compute = mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
    elif distribution.ndim == 5:
        pass
    else:
        raise ValueError(
            "distribution must have shape (n_phi, n_species, n_mesh, n_vp, n_mu) "
            "or (n_phi, n_species, n_i, n_j, n_vp, n_mu)"
        )
    return abs_b, curl_normb_y, jac_over_b2, is_compute


_jitted_maxwell_field_inputs_kernel = jax.jit(maxwell_field_inputs_kernel)
_jitted_maxwell_co_qn_kernel = jax.jit(maxwell_co_qn_kernel)
_jitted_maxwell_b_qn_kernel = jax.jit(maxwell_b_qn_kernel)
_jitted_maxwell_b_amps_law_kernel = jax.jit(maxwell_b_amps_law_kernel)
_jitted_maxwell_b_bpar_kernel = jax.jit(maxwell_b_bpar_kernel)


@jax.jit
def _jitted_maxwell_field_inputs_vp_streaming_kernel(distribution, arrays):
    if distribution.ndim != 5:
        return maxwell_field_inputs_kernel(distribution, arrays)

    abs_b, curl_normb_y, jac_over_b2, is_compute = _maxwell_mesh_factors(distribution, arrays)
    moment_weight_0, moment_weight_vp, moment_weight_vp2, moment_weight_mu, moment_weight_vp_mu = (
        _field_velocity_weight_terms(
            arrays["vp"],
            arrays["mu"],
            arrays["vp_weights"],
            arrays["mu_weights"],
        )
    )
    phi_mesh_shape = distribution.shape[0], distribution.shape[2]
    zero = jnp.zeros(phi_mesh_shape, dtype=distribution.dtype)
    charge_density_co = zero
    current_density_co = zero
    charge_density = zero
    current_density = zero
    parallel_density = zero
    parallel_current_density = zero
    magnetic_density = zero
    magnetic_current_density = zero

    for v_index in range(int(distribution.shape[3])):
        f_v = distribution[..., v_index, :]
        charge_density_co = charge_density_co + _reduce_species_mu(
            f_v,
            arrays["prefac_co_qn"],
            moment_weight_0[v_index],
        )
        current_density_co = current_density_co + _reduce_species_mu(
            f_v,
            arrays["prefac_co_qn"],
            moment_weight_vp[v_index],
            species_factor=arrays["prefac_bps"],
        )
        charge_density = charge_density + _reduce_species_mu(
            f_v,
            arrays["charge"],
            moment_weight_0[v_index],
        )
        current_density = current_density + _reduce_species_mu(
            f_v,
            arrays["charge"],
            moment_weight_vp[v_index],
            species_factor=arrays["prefac_bps"],
        )
        parallel_density = parallel_density + _reduce_species_mu(
            f_v,
            arrays["prefac_b_amp"],
            moment_weight_vp[v_index],
        )
        parallel_current_density = parallel_current_density + _reduce_species_mu(
            f_v,
            arrays["prefac_b_amp"],
            moment_weight_vp2[v_index],
            species_factor=arrays["prefac_bps"],
        )
        magnetic_density = magnetic_density + _reduce_species_mu(
            f_v,
            arrays["prefac_b_bpar"],
            moment_weight_mu[v_index],
        )
        magnetic_current_density = magnetic_current_density + _reduce_species_mu(
            f_v,
            arrays["prefac_b_bpar"],
            moment_weight_vp_mu[v_index],
            species_factor=arrays["prefac_bps"],
        )

    co_qn = jac_over_b2[None, :] * (abs_b[None, :] * charge_density_co + curl_normb_y[None, :] * current_density_co)
    b_qn = abs_b[None, :] * charge_density + curl_normb_y[None, :] * current_density
    b_qn = jnp.where(is_compute[None, :] == 1.0, b_qn, 0.0)
    b_amps_law = abs_b[None, :] * parallel_density + curl_normb_y[None, :] * parallel_current_density
    b_amps_law = jnp.where(is_compute[None, :] == 1.0, b_amps_law, 0.0)
    b_bpar = abs_b[None, :] * magnetic_density + curl_normb_y[None, :] * magnetic_current_density
    return co_qn, b_qn, b_amps_law, b_bpar


def _field_velocity_weight_terms(vp, mu, vp_weights, mu_weights):
    velocity_weight = jnp.pi * vp_weights[:, None] * mu_weights[None, :]
    vp_axis = vp[:, None]
    mu_axis = mu[None, :]
    return (
        velocity_weight,
        velocity_weight * vp_axis,
        velocity_weight * vp_axis * vp_axis,
        velocity_weight * mu_axis,
        velocity_weight * vp_axis * mu_axis,
    )


def _reduce_species_velocity(distribution, species_weight, velocity_weight, *, species_factor=None):
    if distribution.ndim == 6:
        if species_factor is None:
            return jnp.einsum("s,psijvl,vl->pij", species_weight, distribution, velocity_weight, optimize=True)
        return jnp.einsum(
            "s,s,psijvl,vl->pij",
            species_weight,
            species_factor,
            distribution,
            velocity_weight,
            optimize=True,
        )
    if distribution.ndim == 5:
        if species_factor is None:
            return jnp.einsum("s,psmvl,vl->pm", species_weight, distribution, velocity_weight, optimize=True)
        return jnp.einsum(
            "s,s,psmvl,vl->pm",
            species_weight,
            species_factor,
            distribution,
            velocity_weight,
            optimize=True,
        )
    raise ValueError(f"unsupported distribution rank: {distribution.ndim}")


def _reduce_species_mu(distribution_v, species_weight, mu_weight, *, species_factor=None):
    if species_factor is None:
        return jnp.einsum("s,psml,l->pm", species_weight, distribution_v, mu_weight, optimize=True)
    return jnp.einsum(
        "s,s,psml,l->pm",
        species_weight,
        species_factor,
        distribution_v,
        mu_weight,
        optimize=True,
    )


def mesh_array_to_tile(values, arrays, *, tile_shape):
    """Scatter compressed mesh values to a structured tile."""

    structured = arrays.get("structured")
    if structured is None:
        raise ValueError("structured metadata is required for structured field inputs")
    return _mesh_array_to_tile(values, structured, tile_shape=tuple(tile_shape))


def field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights):
    """Backward-compatible wrapper around ``math_ops.quadrature``."""

    return _field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights)


def field_moment_weights(vp, mu, vp_weights, mu_weights):
    """Backward-compatible wrapper around ``math_ops.quadrature``."""

    return _field_moment_weights(vp, mu, vp_weights, mu_weights)
