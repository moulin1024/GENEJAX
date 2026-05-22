"""Array-in/array-out JAX operators for the JAX-first runtime."""

from __future__ import annotations

from .types import JaxFieldInputs, JaxStaticContext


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


def static_rhs_jax(f, phi, apar, bpar, static: JaxStaticContext, *, dfdvp=None, hyp_vp=None):
    """Compute static Vlasov RHS without leaving JAX arrays."""

    import jax

    if dfdvp is not None and hyp_vp is not None:
        def plane_body_with_terms(f_plane, phi_plane, apar_plane, bpar_plane, dfdvp_plane, hyp_vp_plane):
            return static.static_kernel_with_vp_terms(
                f_plane,
                phi_plane,
                apar_plane,
                bpar_plane,
                dfdvp_plane,
                hyp_vp_plane,
                static.static_species_params,
                static.static_arrays,
                static.static_prefactors,
            )

        return jax.vmap(plane_body_with_terms, in_axes=(0, 0, 0, 0, 0, 0))(
            f,
            phi,
            apar,
            bpar,
            dfdvp,
            hyp_vp,
        )

    def plane_body(f_plane, phi_plane, apar_plane, bpar_plane):
        return static.static_kernel(
            f_plane,
            phi_plane,
            apar_plane,
            bpar_plane,
            static.static_species_params,
            static.static_arrays,
            static.static_prefactors,
        )

    return jax.vmap(plane_body, in_axes=(0, 0, 0, 0))(f, phi, apar, bpar)


def collision_moments_jax(f, static: JaxStaticContext):
    """Compute BGK collision moments for all planes."""

    import jax

    return jax.vmap(
        lambda f_plane: _jax_collision_moments(
            f_plane,
            static.collision_arrays,
            static.collision_params,
        )
    )(f)


def coulomb_logarithm_jax(moments, static: JaxStaticContext):
    """Compute Coulomb logarithm for all planes."""

    import jax

    return jax.vmap(lambda item: _jax_coulomb_logarithm(item, static.collision_params))(moments)


def collision_rhs_jax(f, collog, static: JaxStaticContext):
    """Compute BGK collision RHS without host conversion."""

    import jax
    import jax.numpy as jnp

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
        moments = collision_moments_jax(f, static)
        collog = coulomb_logarithm_jax(moments, static)
    return jax.vmap(plane_body, in_axes=(0, 0))(f, collog)


def field_inputs_jax(f, static: JaxStaticContext) -> JaxFieldInputs:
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


def _field_inputs_kernel(f, arrays):
    """Separable Maxwell-input reduction over velocity space.

    The velocity-space volume factor contains
    ``bps = |B| + c_s * vp * curl(b)``.  The previous JAX path multiplied by a
    dense ``(species, mesh, vp, mu)`` area tensor before reducing.  This kernel
    first computes the five velocity moments needed by all Maxwell inputs, then
    applies the mesh/species factors.
    """

    import jax.numpy as jnp

    jacobian = arrays["jacobian"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    is_compute = arrays["is_compute"]
    charge = arrays["charge"]
    prefac_co_qn = arrays["prefac_co_qn"]
    prefac_b_amp = arrays["prefac_b_amp"]
    prefac_b_bpar = arrays["prefac_b_bpar"]
    prefac_bps = arrays["prefac_bps"]
    weights = arrays["field_velocity_weights"]
    jac_over_b2 = jacobian / (abs_b * abs_b)

    moments = jnp.einsum("psmvl,kvl->psmk", f, weights, optimize=True)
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


def ohms_inputs_jax(f, df_pre_dynamic, static: JaxStaticContext, *, dfdvp=None):
    """Compute Ohm-law lambda and RHS buffers for all planes."""

    arrays = static.ohms_arrays
    if dfdvp is None:
        return _get_ohms_inputs_from_f_kernel()(f, df_pre_dynamic, arrays)
    return static.ohms_kernel(df_pre_dynamic, dfdvp, arrays)


def _get_ohms_inputs_from_f_kernel():
    kernel = getattr(ohms_inputs_jax, "_from_f_kernel", None)
    if kernel is None:
        import jax

        kernel = jax.jit(_ohms_inputs_from_f_kernel)
        ohms_inputs_jax._from_f_kernel = kernel
    return kernel


def _ohms_inputs_from_f_kernel(f, df_pre_dynamic, arrays):
    return _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays)


def _ohms_inputs_from_f_reduced_kernel(f, df_pre_dynamic, arrays):
    """Compute Ohm-law inputs without materializing the full ``df/dvp`` array."""

    import jax.numpy as jnp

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

    velocity_area_vp = jnp.pi * vp_weights[:, None] * mu_weights[None, :] * vp[:, None]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    inv_dv = 1.0 / (vp[1] - vp[0])

    lambda_base = jnp.zeros(f.shape[0:1] + f.shape[2:3], dtype=f.dtype)
    lambda_curl = jnp.zeros_like(lambda_base)
    for offset, coefficient in ((2, -1.0 / 12.0), (1, 2.0 / 3.0), (-1, -2.0 / 3.0), (-2, 1.0 / 12.0)):
        target_v, source_v = _vp_shift_slices(offset)
        f_source = f[:, :, :, source_v, :]
        velocity_area_vp_target = velocity_area_vp[target_v, :]
        velocity_area_vp2_target = velocity_area_vp2[target_v, :]
        lambda_base = lambda_base + coefficient * inv_dv * jnp.einsum(
            "s,vl,psmvl->pm",
            lambda_prefactors,
            velocity_area_vp_target,
            f_source,
            optimize=True,
        )
        lambda_curl = lambda_curl + coefficient * inv_dv * jnp.einsum(
            "s,s,vl,psmvl->pm",
            lambda_prefactors,
            prefac_bps,
            velocity_area_vp2_target,
            f_source,
            optimize=True,
        )

    b_base = jnp.einsum(
        "s,vl,psmvl->pm",
        b_prefactors,
        velocity_area_vp,
        df_pre_dynamic,
        optimize=True,
    )
    b_curl = jnp.einsum(
        "s,s,vl,psmvl->pm",
        b_prefactors,
        prefac_bps,
        velocity_area_vp2,
        df_pre_dynamic,
        optimize=True,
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


def _ohms_inputs_kernel(df_pre_dynamic, dfdvp, arrays):
    """JIT body for Ohm-law buffers.

    The PARALLAX weights contain ``bps = |B| + c_s * vp * curl(b)``.  Keeping
    this factor separated avoids reading two full ``(species, mesh, vp, mu)``
    dense weight tensors on every RK4 stage.
    """

    import jax.numpy as jnp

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

    velocity_area_vp = jnp.pi * vp_weights[:, None] * mu_weights[None, :] * vp[:, None]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]

    lambda_base = jnp.einsum(
        "s,vl,psmvl->pm",
        lambda_prefactors,
        velocity_area_vp,
        dfdvp,
        optimize=True,
    )
    lambda_curl = jnp.einsum(
        "s,s,vl,psmvl->pm",
        lambda_prefactors,
        prefac_bps,
        velocity_area_vp2,
        dfdvp,
        optimize=True,
    )
    b_base = jnp.einsum(
        "s,vl,psmvl->pm",
        b_prefactors,
        velocity_area_vp,
        df_pre_dynamic,
        optimize=True,
    )
    b_curl = jnp.einsum(
        "s,s,vl,psmvl->pm",
        b_prefactors,
        prefac_bps,
        velocity_area_vp2,
        df_pre_dynamic,
        optimize=True,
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
    import jax.numpy as jnp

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


def _vp_shift_slices(offset: int) -> tuple[slice, slice]:
    if offset == 2:
        return slice(None, -2), slice(2, None)
    if offset == 1:
        return slice(None, -1), slice(1, None)
    if offset == -1:
        return slice(1, None), slice(None, -1)
    if offset == -2:
        return slice(2, None), slice(None, -2)
    raise ValueError(f"unsupported vp offset {offset}")


def dynamic_rhs_jax(f, e_parallel, static: JaxStaticContext, *, dfdvp=None):
    """Compute explicit-induction Vlasov RHS for all planes."""

    import jax.numpy as jnp

    arrays = static.field_input_arrays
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
    kernel = getattr(dynamic_rhs_jax, "_from_f_kernel", None)
    if kernel is None:
        import jax

        kernel = jax.jit(_dynamic_rhs_from_f_kernel)
        dynamic_rhs_jax._from_f_kernel = kernel
    return kernel


def _dynamic_rhs_from_f_kernel(f, e_parallel, arrays):
    import jax.numpy as jnp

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
    inv_dv = 1.0 / (arrays["vp"][1] - arrays["vp"][0])
    out = jnp.zeros_like(f)
    for offset, coefficient in ((2, -1.0 / 12.0), (1, 2.0 / 3.0), (-1, -2.0 / 3.0), (-2, 1.0 / 12.0)):
        target_v, source_v = _vp_shift_slices(offset)
        out = out.at[:, :, :, target_v, :].add(
            coefficient * inv_dv * prefactor * f[:, :, :, source_v, :]
        )
    return out


def centered_vp_derivative_jax(f, vp):
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    return _get_centered_vp_derivative_kernel()(f, vp)


def _get_centered_vp_derivative_kernel():
    kernel = getattr(centered_vp_derivative_jax, "_kernel", None)
    if kernel is None:
        import jax

        kernel = jax.jit(_centered_vp_derivative_kernel)
        centered_vp_derivative_jax._kernel = kernel
    return kernel


def _centered_vp_derivative_kernel(f, vp):
    import jax.numpy as jnp

    dv = vp[1] - vp[0]
    left2, left1, right1, right2 = _vp_neighbor_arrays(f, jnp)
    return (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0) / dv


def centered_vp_terms_jax(f, static: JaxStaticContext):
    """Fourth-order ``vp`` derivative and hyperdiffusion terms for all planes."""

    return _get_centered_vp_terms_kernel()(f, static.ohms_arrays["vp"], static.static_prefactors["prefac_hyp_vp"])


def _get_centered_vp_terms_kernel():
    kernel = getattr(centered_vp_terms_jax, "_kernel", None)
    if kernel is None:
        import jax

        kernel = jax.jit(_centered_vp_terms_kernel)
        centered_vp_terms_jax._kernel = kernel
    return kernel


def _centered_vp_terms_kernel(f, vp, prefac_hyp_vp):
    import jax.numpy as jnp

    dv = vp[1] - vp[0]
    left2, left1, right1, right2 = _vp_neighbor_arrays(f, jnp)
    dfdvp = (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0) / dv
    hyp_vp = -prefac_hyp_vp * (left2 - 4.0 * left1 + 6.0 * f - 4.0 * right1 + right2)
    return dfdvp, hyp_vp


def _vp_neighbor_arrays(f, jnp):
    zero1 = jnp.zeros_like(f[:, :, :, :1, :])
    zero2 = jnp.zeros_like(f[:, :, :, :2, :])
    right1 = jnp.concatenate((f[:, :, :, 1:, :], zero1), axis=3)
    right2 = jnp.concatenate((f[:, :, :, 2:, :], zero2), axis=3)
    left1 = jnp.concatenate((zero1, f[:, :, :, :-1, :]), axis=3)
    left2 = jnp.concatenate((zero2, f[:, :, :, :-2, :]), axis=3)
    return left2, left1, right1, right2
