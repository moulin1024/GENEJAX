"""Single-species static Vlasov RHS kernel over (mesh, vp, mu)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from genejax.kinetic._stencils import (
    vp_terms_all,
    xz_distribution_stencils_and_arakawa,
    y_first_hyper,
    y_first_hyper_toroidal,
)


@custom_vmap
def _batchable_barrier(values):
    """Preserve the fusion boundary under species vmap on JAX 0.4.34."""
    return jax.lax.optimization_barrier(values)


@_batchable_barrier.def_vmap
def _batchable_barrier_rule(axis_size, in_batched, values):
    return jax.lax.optimization_barrier(values), in_batched[0]


def static_species_kernel(
    f,
    phi,
    apar,
    bpar,
    field_terms,
    species_params,
    arrays,
    psolvers,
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
    f_toroidal=None,
    phi_index=None,
    use_lax_mu_map: bool = False,
    rhs_part: str = "full",
    parallel_stencil: str | None = None,
    map_backend: str | None = None,
    map_batch_rows: int | None = None,
    fuse_y_maps: bool | None = None,
):

    mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
    prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * psolvers["rho_over_l"] / charge
    prefac_orth = psolvers["rho_over_l"] / charge
    prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
    if with_em_flutter:
        prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        prefac_flutter_vp = with_em_flutter_param * psolvers["rho_over_l"] / jnp.sqrt(
            2.0 * mass * temp_scaling
        )
    else:
        prefac_flutter_xyz = jnp.asarray(0.0, dtype=f.dtype)
        prefac_flutter_vp = jnp.asarray(0.0, dtype=f.dtype)

    n_mu = f.shape[2]
    vp_row = arrays["vp"][None, :]
    bps = arrays["abs_b"][:, None] + prefac_bps * arrays["curl_normb_y"][:, None] * vp_row
    grad_h_x_base = charge * field_terms["dphidx"] + mass * field_terms["dh2dx"]
    grad_h_y_base = charge * field_terms["dphidy"] + mass * field_terms["dh2dy"]
    grad_h_z_base = charge * field_terms["dphidz"] + mass * field_terms["dh2dz"]
    grad_h_x_mu = temp_scaling * arrays["dabs_bdx"]
    grad_h_y_mu = temp_scaling * arrays["dabs_bdy"]
    grad_h_z_mu = temp_scaling * arrays["dabs_bdz"]
    if with_bpar:
        grad_h_x_mu = grad_h_x_mu + prefac_bpar * field_terms["dbpdx"]
        grad_h_y_mu = grad_h_y_mu + prefac_bpar * field_terms["dbpdy"]
        grad_h_z_mu = grad_h_z_mu + prefac_bpar * field_terms["dbpdz"]
    zeta_base_no_mu = (
        charge * phi[..., None]
        - prefac_flutter_xyz * apar[..., None] * vp_row
        + mass * field_terms["h2"][..., None]
    )
    if rhs_part == "local":
        dfdy_all, hyp_y_all = jnp.zeros_like(f), jnp.zeros_like(f)
    elif f_toroidal is None:
        dfdy_all, hyp_y_all = y_first_hyper(
            f,
            arrays["maps"],
            arrays["y_prefac"],
            with_hyp_y=with_hyp_y,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
        )
    else:
        dfdy_all, hyp_y_all = y_first_hyper_toroidal(
            f,
            f_toroidal,
            arrays["maps"],
            arrays["y_prefac"],
            phi_index,
            with_hyp_y=with_hyp_y,
            parallel_stencil=parallel_stencil,
            map_backend=map_backend,
            map_batch_rows=map_batch_rows,
            fuse_y_maps=fuse_y_maps,
        )
    if rhs_part == "toroidal":
        dfdvp_stage_all, hyp_vp_stage_all = jnp.zeros_like(f), jnp.zeros_like(f)
    elif use_external_vp_terms:
        dfdvp_stage_all = dfdvp_all
        hyp_vp_stage_all = hyp_vp_all
    else:
        dfdvp_stage_all, hyp_vp_stage_all = vp_terms_all(
            f,
            psolvers["prefac_cd_vp"],
            psolvers["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )

    # Keep mapped toroidal reductions separate from velocity-stencil consumers.
    # Fusing these paths for vp=20, mu=16 produces a spilling GPU kernel (see
    # docs/parallelism/phi_species_slowdown_20260910.md). The barrier is an
    # identity and leaves the stencil formulas unchanged.
    dfdy_all, hyp_y_all, dfdvp_stage_all, hyp_vp_stage_all = _batchable_barrier(
        (dfdy_all, hyp_y_all, dfdvp_stage_all, hyp_vp_stage_all)
    )

    def mu_body(m_index):
        mu_value = arrays["mu"][m_index]
        grad_h_x = grad_h_x_base + mu_value * grad_h_x_mu
        grad_h_y = grad_h_y_base + mu_value * grad_h_y_mu
        grad_h_z = grad_h_z_base + mu_value * grad_h_z_mu
        f_mu = f[:, :, m_index]
        dfdy = dfdy_all[:, :, m_index]
        hyp_y = hyp_y_all[:, :, m_index]
        if rhs_part == "toroidal":
            # Exactly the distribution-y terms of the full operator. Field
            # derivatives remain complete, including nonlinear polarization.
            pb_y = -dfdy * (
                -arrays["gyx"][:, None]
                * (grad_h_z[..., None] - prefac_flutter_xyz * field_terms["dadz"][..., None] * vp_row)
                + arrays["gyz"][:, None]
                * (grad_h_x[..., None] - prefac_flutter_xyz * field_terms["dadx"][..., None] * vp_row)
            )
            bx_y = pb_y * arrays["inv_g"][:, None] * prefac_orth
            bs_y = -2.0 * prefac_par * arrays["abs_b"][:, None] * dfdy * vp_row
            bs_y = bs_y + 2.0 * prefac_orth * vp_row * vp_row * (
                (arrays["dgyzdx_over_g"] - arrays["dgyxdz_over_g"])[:, None] * dfdy
            )
            bs_y = bs_y * temp_scaling
            return ((bs_y + bx_y) / bps + hyp_y) * arrays["is_compute"][:, None]
        zeta_base = zeta_base_no_mu
        if with_bpar:
            zeta_base = zeta_base + prefac_bpar * mu_value * bpar[..., None]
        arakawa_bracket, dfdx, dfdz, hyp_xz, dif_xz = xz_distribution_stencils_and_arakawa(
            zeta_base,
            f_mu,
            arrays["neighbor"],
            psolvers["prefac_cd_xz"],
            psolvers["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )
        dfdvp = dfdvp_stage_all[:, :, m_index]
        hyp_vp = hyp_vp_stage_all[:, :, m_index]

        grad_h_y_flutter = grad_h_y[..., None] - prefac_flutter_xyz * field_terms["dady"][..., None] * vp_row
        pb = psolvers["prefac_arakawa"] * arakawa_bracket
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
            * (grad_h_z[..., None] - prefac_flutter_xyz * field_terms["dadz"][..., None] * vp_row)
            + arrays["gyz"][:, None]
            * (grad_h_x[..., None] - prefac_flutter_xyz * field_terms["dadx"][..., None] * vp_row)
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
        vp_adv = prefac_par * arrays["abs_b"][:, None] * grad_h_y[..., None] * dfdvp
        vp_adv = vp_adv - prefac_orth * curvature_grad[..., None] * vp_row * dfdvp
        vp_adv = vp_adv - prefac_flutter_vp * arrays["inv_g"][:, None] * flutter_grad[..., None] * dfdvp

        return (
            (bs_adv + bx_adv + vp_adv) / bps
            + hyp_xz
            + hyp_vp
            + hyp_y
            + dif_xz
        ) * arrays["is_compute"][:, None]

    if use_lax_mu_map:
        mu_planes = jax.lax.map(mu_body, jnp.arange(n_mu))
    else:
        mu_planes = jax.vmap(mu_body)(jnp.arange(n_mu))
    return jnp.transpose(mu_planes, (1, 2, 0))
