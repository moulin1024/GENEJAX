"""Array-in/array-out JAX operators for the JAX-first runtime."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.numerics.gmg_linear_solves import structured_tiles_to_compressed_fields

from .array_ops import (
    CENTERED_4TH_OFFSETS,
    centered_derivative_4th,
    hyperdiffusion_4th,
    shifted_derivative_reduction,
    vp_shift_slices,
)
from genejax.numerics.velocity_space import (
    COLLISION_MOMENT_BASIS,
    FIELD_MOMENT_BASIS,
    GYRO_VP_MOMENT_BASIS,
    PHI_SPECIES_MESH_VP_MU,
    PLANE_SPECIES_MESH_VP_MU,
    make_velocity_quadrature,
    reduce_species_velocity,
    velocity_moment_weights,
    velocity_moments,
)
from .types import JaxFieldInputs, JaxStaticContext


def _jax_collision_moments(f_stack, arrays, params):

    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * params["rho_over_l"] / charge
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    quadrature = make_velocity_quadrature(vp, mu, arrays["vp_weights"], arrays["mu_weights"])
    moments = velocity_moments(
        f_stack,
        quadrature,
        COLLISION_MOMENT_BASIS,
        layout=PLANE_SPECIES_MESH_VP_MU,
    )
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

    electron_index = params["electron_index"]
    dens = moments[:, 0, electron_index]
    temp = moments[:, 2, electron_index]
    sqlambda_d = params["prefac_sqlambda_d"] * temp / dens
    sqlambda_db = params["prefac_sqlambda_db"] / temp
    sqlambda_l = params["prefac_sqlambda_l"] / (temp * temp)
    return 0.5 * jnp.log(1.0 + sqlambda_d / (sqlambda_db + sqlambda_l))


def static_rhs(f, phi, apar, bpar, static: JaxStaticContext, *, dfdvp=None, hyp_vp=None):
    """Compute static Vlasov RHS without leaving JAX arrays."""

    if f.ndim != 5:
        raise ValueError(
            "static_rhs requires a full toroidal distribution with shape "
            "(n_phi, n_species, n_mesh, n_vp, n_mu). Single-plane static RHS is physically invalid."
        )
    phi = _field_state_to_compressed(phi, static)
    apar = _field_state_to_compressed(apar, static)
    bpar = _field_state_to_compressed(bpar, static)
    if dfdvp is not None and hyp_vp is not None:
        return static.static_toroidal_kernel_with_vp_terms(
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
            static.static_species_params,
            static.static_arrays,
            static.static_prefactors,
        )
    return static.static_toroidal_kernel(
        f,
        phi,
        apar,
        bpar,
        static.static_species_params,
        static.static_arrays,
        static.static_prefactors,
    )


def collision_moments(f, static: JaxStaticContext):
    """Compute BGK collision moments for all planes."""


    return jax.vmap(
        lambda f_plane: _jax_collision_moments(
            f_plane,
            static.collision_arrays,
            static.collision_params,
        )
    )(f)


def coulomb_logarithm(moments, static: JaxStaticContext):
    """Compute Coulomb logarithm for all planes."""


    return jax.vmap(lambda item: _jax_coulomb_logarithm(item, static.collision_params))(moments)


def collision_rhs(f, collog, static: JaxStaticContext):
    """Compute BGK collision RHS without host conversion."""


    if static.config.coll_type_id != 1:
        return jnp.zeros_like(f)

    def plane_body(f_plane, collog_plane):
        return static.collision_kernel(
            f_plane,
            collog_plane,
            static.collision_arrays,
            static.collision_params,
        )

    if collog is None:
        moments = collision_moments(f, static)
        collog = coulomb_logarithm(moments, static)
    return jax.vmap(plane_body, in_axes=(0, 0))(f, collog)


def field_inputs(f, static: JaxStaticContext) -> JaxFieldInputs:
    """Compute Maxwell-equation input buffers for all planes."""

    co_qn, b_qn, b_amps_law, b_bpar = static.field_inputs_kernel(
        f,
        static.field_input_arrays,
    )
    return JaxFieldInputs(
        co_qn=co_qn,
        b_qn=b_qn,
        b_amps_law=b_amps_law,
        b_bpar=b_bpar,
    )


def field_inputs_kernel(f, arrays):
    """Separable Maxwell-input reduction over velocity space.

    The velocity-space volume factor contains
    ``bps = |B| + c_s * vp * curl(b)``.  The previous JAX path multiplied by a
    dense ``(species, mesh, vp, mu)`` area tensor before reducing.  This kernel
    first computes the five velocity moments needed by all Maxwell inputs, then
    applies the mesh/species factors.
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

    quadrature = make_velocity_quadrature(arrays["vp"], arrays["mu"], arrays["vp_weights"], arrays["mu_weights"])
    moments = velocity_moments(f, quadrature, FIELD_MOMENT_BASIS, layout=PHI_SPECIES_MESH_VP_MU)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_mu = moments[..., 3]
    moment_vp_mu = moments[..., 4]

    abs_factor = abs_b[None, None, :]
    curl_factor = prefac_bps[None, :, None] * curl_normb_y[None, None, :]
    density_like = abs_factor * moment_0 + curl_factor * moment_vp
    parallel_like = abs_factor * moment_vp + curl_factor * moment_vp2
    magnetic_like = abs_factor * moment_mu + curl_factor * moment_vp_mu

    co_qn = jnp.sum(prefac_co_qn[None, :, None] * density_like, axis=1) * jac_over_b2[None, :]
    b_qn = jnp.sum(charge[None, :, None] * density_like, axis=1)
    b_amps_law = jnp.sum(prefac_b_amp[None, :, None] * parallel_like, axis=1)
    b_bpar = jnp.sum(prefac_b_bpar[None, :, None] * magnetic_like, axis=1)

    b_qn = jnp.where(is_compute[None, :] == 1.0, b_qn, 0.0)
    b_amps_law = jnp.where(is_compute[None, :] == 1.0, b_amps_law, 0.0)
    return co_qn, b_qn, b_amps_law, b_bpar


def ohms_inputs(f, df_pre_dynamic, static: JaxStaticContext, *, dfdvp=None):
    """Compute Ohm-law lambda and RHS buffers for all planes."""

    arrays = static.ohms_arrays
    if dfdvp is None:
        return _get_ohms_inputs_from_f_kernel()(f, df_pre_dynamic, arrays)
    return static.ohms_kernel(df_pre_dynamic, dfdvp, arrays)


def _get_ohms_inputs_from_f_kernel():
    kernel = getattr(ohms_inputs, "_from_f_kernel", None)
    if kernel is None:

        kernel = jax.jit(_ohms_inputs_from_f_kernel)
        ohms_inputs._from_f_kernel = kernel
    return kernel


def _ohms_inputs_from_f_kernel(f, df_pre_dynamic, arrays):
    return _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays)


def _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays):
    """Compute Ohm-law inputs without materializing the full ``df/dvp`` array."""


    lambda_prefactors = arrays["lambda_prefactors"]
    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = shifted_derivative_reduction(
        f,
        vp,
        lambda target_v, source: reduce_species_velocity(
            source,
            lambda_prefactors,
            velocity_area_vp[target_v, :],
        )
    )
    lambda_curl = shifted_derivative_reduction(
        f,
        vp,
        lambda target_v, source: reduce_species_velocity(
            source,
            lambda_prefactors,
            velocity_area_vp2[target_v, :],
            species_factor=prefac_bps,
        ),
    )

    b_base = reduce_species_velocity(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp,
    )
    b_curl = reduce_species_velocity(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    return _finish_ohms_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def ohms_inputs_kernel(df_pre_dynamic, dfdvp, arrays):
    """JIT body for Ohm-law buffers.

    The PARALLAX weights contain ``bps = |B| + c_s * vp * curl(b)``.  Keeping
    this factor separated avoids reading two full ``(species, mesh, vp, mu)``
    dense weight tensors on every RK4 stage.
    """


    lambda_prefactors = arrays["lambda_prefactors"]
    b_prefactors = arrays["b_prefactors"]
    prefac_bps = arrays["prefac_bps"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    not_in_target = arrays["not_in_target"]
    vp = arrays["vp"]
    vp_weights = arrays["vp_weights"]
    mu_weights = arrays["mu_weights"]

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = reduce_species_velocity(
        dfdvp,
        lambda_prefactors,
        velocity_area_vp,
    )
    lambda_curl = reduce_species_velocity(
        dfdvp,
        lambda_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )
    b_base = reduce_species_velocity(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp,
    )
    b_curl = reduce_species_velocity(
        df_pre_dynamic,
        b_prefactors,
        velocity_area_vp2,
        species_factor=prefac_bps,
    )

    return _finish_ohms_inputs(
        lambda_base,
        lambda_curl,
        b_base,
        b_curl,
        abs_b,
        curl_normb_y,
        is_compute,
        not_in_target,
    )


def _finish_ohms_inputs(
    lambda_base,
    lambda_curl,
    b_base,
    b_curl,
    abs_b,
    curl_normb_y,
    is_compute,
    not_in_target,
):

    lambda_full = abs_b[None, :] * lambda_base + curl_normb_y[None, :] * lambda_curl
    b_full = abs_b[None, :] * b_base + curl_normb_y[None, :] * b_curl
    b_full = jnp.where(is_compute[None, :] == 1.0, b_full, 0.0)
    lambda_full = jnp.where(is_compute[None, :] == 1.0, lambda_full, 0.0)
    lambda_full = jnp.where(
        (is_compute[None, :] != 1.0) & (not_in_target[None, :] == 0.0),
        1.0,
        lambda_full,
    )
    return lambda_full, b_full


def dynamic_rhs(f, e_parallel, static: JaxStaticContext, *, dfdvp=None):
    """Compute explicit-induction Vlasov RHS for all planes."""


    arrays = static.field_input_arrays
    e_parallel = _field_state_to_compressed(e_parallel, static)
    if dfdvp is None:
        return _get_dynamic_rhs_from_f_kernel()(f, e_parallel, arrays)
    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    return (
        prefac_norm[None, :, None, None, None]
        * e_parallel[:, None, :, None, None]
        * dfdvp
        * is_compute[None, None, :, None, None]
    )


def _get_dynamic_rhs_from_f_kernel():
    kernel = getattr(dynamic_rhs, "_from_f_kernel", None)
    if kernel is None:

        kernel = jax.jit(_dynamic_rhs_from_f_kernel)
        dynamic_rhs._from_f_kernel = kernel
    return kernel


def _dynamic_rhs_from_f_kernel(f, e_parallel, arrays):

    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    prefactor = (
        prefac_norm[None, :, None, None, None]
        * e_parallel[:, None, :, None, None]
        * is_compute[None, None, :, None, None]
    )
    out = jnp.zeros_like(f)
    inv_dv = 1.0 / (arrays["vp"][1] - arrays["vp"][0])
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        out = out.at[:, :, :, target_v, :].add(
            coefficient * inv_dv * prefactor * f[:, :, :, source_v, :]
        )
    return out


def centered_vp_derivative(f, vp):
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    return _get_centered_vp_derivative_kernel()(f, vp)


def _get_centered_vp_derivative_kernel():
    kernel = getattr(centered_vp_derivative, "_kernel", None)
    if kernel is None:

        kernel = jax.jit(_centered_vp_derivative_kernel)
        centered_vp_derivative._kernel = kernel
    return kernel


def _centered_vp_derivative_kernel(f, vp):
    return centered_derivative_4th(f, vp)


def centered_vp_terms(f, static: JaxStaticContext):
    """Fourth-order ``vp`` derivative and hyperdiffusion terms for all planes."""

    return _get_centered_vp_terms_kernel()(f, static.ohms_arrays["vp"], static.static_prefactors["prefac_hyp_vp"])


def _get_centered_vp_terms_kernel():
    kernel = getattr(centered_vp_terms, "_kernel", None)
    if kernel is None:

        kernel = jax.jit(_centered_vp_terms_kernel)
        centered_vp_terms._kernel = kernel
    return kernel


def _centered_vp_terms_kernel(f, vp, prefac_hyp_vp):
    return centered_derivative_4th(f, vp), hyperdiffusion_4th(f, prefac_hyp_vp)


def _field_state_to_compressed(values, static: JaxStaticContext):
    if values.ndim >= 3 and "gmg_hierarchy" in static.field_solver_arrays:
        return structured_tiles_to_compressed_fields(values, static)
    return values
