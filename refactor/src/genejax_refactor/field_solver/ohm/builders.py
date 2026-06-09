"""Build dynamic Ohm-law field inputs."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs.builders import mesh_array_to_tile
from genejax_refactor.field_solver.inputs.types import OhmInputs

CENTERED_4TH_OFFSETS = (
    (2, -1.0 / 12.0),
    (1, 2.0 / 3.0),
    (-1, -2.0 / 3.0),
    (-2, 1.0 / 12.0),
)


def build_ohm_inputs_from_distribution(distribution, pre_dynamic_rhs, arrays) -> OhmInputs:
    """Build Ohm inputs using an internal fourth-order ``d f / d vp``."""

    dfdvp = centered_vp_derivative_4th(distribution, arrays["vp"])
    return build_ohm_inputs_from_dfdvp(pre_dynamic_rhs, dfdvp, arrays)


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

    lambda_prefactors = arrays["lambda_prefactors"]
    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    velocity_area_vp = ohm_velocity_weights(arrays["vp_weights"], arrays["mu_weights"])
    velocity_area_vp2 = velocity_area_vp * arrays["vp"][:, None]

    lambda_base = reduce_species_velocity(dfdvp, lambda_prefactors, velocity_area_vp)
    lambda_curl = reduce_species_velocity(
        dfdvp,
        lambda_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )
    b_base = reduce_species_velocity(pre_dynamic_rhs, b_prefactors, velocity_area_vp)
    b_curl = reduce_species_velocity(
        pre_dynamic_rhs,
        b_prefactors,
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


def centered_vp_derivative_4th(values, vp):
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    zero1 = jnp.zeros_like(values[..., :1, :])
    zero2 = jnp.zeros_like(values[..., :2, :])
    right1 = jnp.concatenate((values[..., 1:, :], zero1), axis=-2)
    right2 = jnp.concatenate((values[..., 2:, :], zero2), axis=-2)
    left1 = jnp.concatenate((zero1, values[..., :-1, :]), axis=-2)
    left2 = jnp.concatenate((zero2, values[..., :-2, :]), axis=-2)
    return (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0) / (vp[1] - vp[0])


def ohm_velocity_weights(vp_weights, mu_weights):
    """Velocity-area weights used by Ohm-law vp moments."""

    return jnp.pi * vp_weights[:, None] * mu_weights[None, :]


def reduce_species_velocity(values, species_weights, velocity_weights, *, species_factor=None):
    """Reduce over species, vp, and mu while preserving plane/mesh axes."""

    if values.ndim == 6:
        if species_factor is None:
            return jnp.einsum("s,vl,psijvl->pij", species_weights, velocity_weights, values, optimize=True)
        return jnp.einsum(
            "s,s,vl,psijvl->pij",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )
    if values.ndim == 5:
        if species_factor is None:
            return jnp.einsum("s,vl,psmvl->pm", species_weights, velocity_weights, values, optimize=True)
        return jnp.einsum(
            "s,s,vl,psmvl->pm",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )
    raise ValueError(f"unsupported value rank: {values.ndim}")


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
