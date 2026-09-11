"""Build dynamic Ohm-law field inputs."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from genejax.field_solver.inputs.builders import mesh_array_to_tile
from genejax.field_solver.inputs.types import OhmInputs
from genejax.math_ops.quadrature import velocity_area_weights
from genejax.math_ops.reductions import reduce_species_velocity
from genejax.math_ops.stencils import (
    centered_vp_derivative_4th as _centered_vp_derivative_4th,
)
from genejax.math_ops.stencils import shifted_vp_derivative_reduction


def build_ohm_inputs_from_distribution(distribution, pre_dynamic_rhs, arrays) -> OhmInputs:
    """Build Ohm inputs using the current GeneJAX reduced ``vp`` derivative path."""

    lambda_ohm, b_ohm = ohm_inputs_from_distribution_kernel(distribution, pre_dynamic_rhs, arrays)
    return OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm)


def build_jitted_ohm_input_runner(arrays) -> Callable[[object, object], OhmInputs]:
    """Build a model-bound JIT runner for Ohm input buffers."""

    @jax.jit
    def run_kernel(distribution, pre_dynamic_rhs):
        return ohm_inputs_from_distribution_kernel(distribution, pre_dynamic_rhs, arrays)

    def run(distribution, pre_dynamic_rhs) -> OhmInputs:
        lambda_ohm, b_ohm = run_kernel(distribution, pre_dynamic_rhs)
        return OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm)

    return run


def build_ohm_inputs_from_dfdvp(pre_dynamic_rhs, dfdvp, arrays) -> OhmInputs:
    """Build Ohm inputs from precomputed ``d f / d vp`` and pre-dynamic RHS."""

    lambda_ohm, b_ohm = ohm_inputs_kernel(pre_dynamic_rhs, dfdvp, arrays)
    return OhmInputs(lambda_ohm=lambda_ohm, b_ohm=b_ohm)


def ohm_inputs_kernel(pre_dynamic_rhs, dfdvp, arrays):
    """Compute ``lambda_ohm`` and ``b_ohm`` buffers.

    Supported array shapes match the field input kernel:

    - ``(n_phi, n_species, n_mesh, n_vp, n_mu)``
    - ``(n_phi, n_species, n_i, n_j, n_vp, n_mu)``
    """

    lambda_psolvers = arrays["lambda_psolvers"]
    b_psolvers = arrays["b_psolvers"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    velocity_area_vp = ohm_velocity_weights(arrays["vp"], arrays["vp_weights"], arrays["mu_weights"])
    velocity_area_vp2 = velocity_area_vp * arrays["vp"][:, None]

    lambda_base = reduce_species_velocity(dfdvp, lambda_psolvers, velocity_area_vp)
    lambda_curl = reduce_species_velocity(
        dfdvp,
        lambda_psolvers,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )
    b_base = reduce_species_velocity(pre_dynamic_rhs, b_psolvers, velocity_area_vp)
    b_curl = reduce_species_velocity(
        pre_dynamic_rhs,
        b_psolvers,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    if pre_dynamic_rhs.ndim == 6:
        tile_shape = pre_dynamic_rhs.shape[2:4]
        abs_b = mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        not_in_target = mesh_array_to_tile(not_in_target, arrays, tile_shape=tile_shape)
    elif pre_dynamic_rhs.ndim != 5:
        raise ValueError(
            "pre_dynamic_rhs must have shape (n_phi, n_species, n_mesh, n_vp, n_mu) "
            "or (n_phi, n_species, n_i, n_j, n_vp, n_mu)"
        )

    return finish_ohm_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def ohm_inputs_from_distribution_kernel(distribution, pre_dynamic_rhs, arrays):
    """Compute Ohm buffers without materializing the full ``df/dvp`` array."""

    b_psolvers = arrays["b_psolvers"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    velocity_area_vp = ohm_velocity_weights(vp, arrays["vp_weights"], arrays["mu_weights"])
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base, lambda_curl = ohm_lambda_components_from_distribution(distribution, arrays)
    b_base = reduce_species_velocity(pre_dynamic_rhs, b_psolvers, velocity_area_vp)
    b_curl = reduce_species_velocity(
        pre_dynamic_rhs,
        b_psolvers,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    if distribution.ndim == 6:
        tile_shape = distribution.shape[2:4]
        abs_b = mesh_array_to_tile(abs_b, arrays, tile_shape=tile_shape)
        curl_normb_y = mesh_array_to_tile(curl_normb_y, arrays, tile_shape=tile_shape)
        is_compute = mesh_array_to_tile(is_compute, arrays, tile_shape=tile_shape)
        not_in_target = mesh_array_to_tile(not_in_target, arrays, tile_shape=tile_shape)
    elif distribution.ndim != 5:
        raise ValueError(
            "distribution must have shape (n_phi, n_species, n_mesh, n_vp, n_mu) "
            "or (n_phi, n_species, n_i, n_j, n_vp, n_mu)"
        )

    return finish_ohm_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def ohm_lambda_components_from_distribution(distribution, arrays):
    """Return current GeneJAX Ohm lambda base/curl components."""

    lambda_psolvers = arrays["lambda_psolvers"]
    prefac_bps = arrays["prefac_bps"]
    if "vp_lambda_weights" in arrays:
        # The transpose of the GLOBAL zero-ghost stencil has already been
        # applied to quadrature weights before slicing them into vp shards.
        # Sum these linear contributions across shards before boundary masks.
        return (reduce_species_velocity(distribution, lambda_psolvers, arrays["vp_lambda_weights"]),
                reduce_species_velocity(distribution, lambda_psolvers, arrays["vp2_lambda_weights"],
                                        species_factor=prefac_bps))
    vp = arrays["vp"]
    velocity_area_vp = ohm_velocity_weights(vp, arrays["vp_weights"], arrays["mu_weights"])
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = shifted_vp_derivative_reduction(
        distribution,
        vp,
        lambda target_v, source: reduce_species_velocity(
            source,
            lambda_psolvers,
            velocity_area_vp[target_v, :],
        ),
    )
    lambda_curl = shifted_vp_derivative_reduction(
        distribution,
        vp,
        lambda target_v, source: reduce_species_velocity(
            source,
            lambda_psolvers,
            velocity_area_vp2[target_v, :],
            species_factor=prefac_bps,
        ),
    )
    return lambda_base, lambda_curl


def centered_vp_derivative_4th(values, vp):
    """Backward-compatible alias for the math-ops stencil."""

    return _centered_vp_derivative_4th(values, vp)


def adjoint_vp_weights(weights, vp):
    """Global D-transpose weights for exact linear Ohm derivative moments."""
    from genejax.math_ops.stencils import CENTERED_4TH_OFFSETS, vp_shift_slices
    result = jnp.zeros_like(weights)
    inv_dv = 1.0 / (vp[1] - vp[0])
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target, source = vp_shift_slices(offset)
        result = result.at[source, :].add(coefficient * inv_dv * weights[target, :])
    return result


def ohm_velocity_weights(vp, vp_weights, mu_weights):
    """Return the current GeneJAX Ohm-law gyro-``vp`` moment weights."""

    return vp[:, None] * velocity_area_weights(vp_weights, mu_weights)


def finish_ohm_inputs(
    lambda_base,
    lambda_curl,
    b_base,
    b_curl,
    abs_b,
    curl_normb_y,
    is_compute,
    not_in_target,
):
    """Apply mesh factors and masks to reduced Ohm components."""

    lambda_ohm = finish_ohm_lambda(lambda_base, lambda_curl, abs_b, curl_normb_y, is_compute, not_in_target)
    b_ohm = finish_ohm_rhs(b_base, b_curl, abs_b, curl_normb_y, is_compute)
    return lambda_ohm, b_ohm


def finish_ohm_lambda(lambda_base, lambda_curl, abs_b, curl_normb_y, is_compute, not_in_target):
    """Apply mesh factors and target masking to ``lambda_ohm``."""

    if lambda_base.ndim == 3:
        lambda_full = abs_b[None, :, :] * lambda_base + curl_normb_y[None, :, :] * lambda_curl
        lambda_full = jnp.where(is_compute[None, :, :] == 1.0, lambda_full, 0.0)
        return jnp.where(
            (is_compute[None, :, :] != 1.0) & (not_in_target[None, :, :] == 0.0),
            1.0,
            lambda_full,
        )
    lambda_full = abs_b[None, :] * lambda_base + curl_normb_y[None, :] * lambda_curl
    lambda_full = jnp.where(is_compute[None, :] == 1.0, lambda_full, 0.0)
    return jnp.where(
        (is_compute[None, :] != 1.0) & (not_in_target[None, :] == 0.0),
        1.0,
        lambda_full,
    )


def finish_ohm_rhs(b_base, b_curl, abs_b, curl_normb_y, is_compute):
    """Apply mesh factors and compute masking to ``b_ohm``."""

    if b_base.ndim == 3:
        b_full = abs_b[None, :, :] * b_base + curl_normb_y[None, :, :] * b_curl
        return jnp.where(is_compute[None, :, :] == 1.0, b_full, 0.0)
    b_full = abs_b[None, :] * b_base + curl_normb_y[None, :] * b_curl
    return jnp.where(is_compute[None, :] == 1.0, b_full, 0.0)
