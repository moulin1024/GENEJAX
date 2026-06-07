from __future__ import annotations

from jax import config

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from genejax.jax._stencils import xz_distribution_stencils, y_first_hyper_toroidal  # noqa: E402
from genejax.jax.operators import static_ohm_b_spatial_derivative_terms_reduced  # noqa: E402
from genejax.jax.static_operator import prepare_field_terms_toroidal  # noqa: E402
from genejax.numerics.velocity_space import (  # noqa: E402
    GYRO_VP_MOMENT_BASIS,
    make_velocity_quadrature,
    velocity_moment_weights,
)


def _ring_neighbor(n_mesh: int):
    base = np.arange(n_mesh, dtype=np.int32)
    return {
        (ox, oz): jnp.asarray((base + ox + 2 * oz) % n_mesh, dtype=jnp.int32)
        for ox in range(-2, 3)
        for oz in range(-2, 3)
    }


def _two_point_maps(n_mesh: int):
    base = np.arange(n_mesh, dtype=np.int32)
    maps = {}
    for shift, name in ((1, "mm"), (2, "m"), (3, "p"), (4, "pp")):
        indices = jnp.stack(
            [
                jnp.asarray((base + shift) % n_mesh, dtype=jnp.int32),
                jnp.asarray((base + shift + 2) % n_mesh, dtype=jnp.int32),
            ],
            axis=1,
        )
        data = jnp.stack(
            [
                jnp.linspace(0.25, 0.55, n_mesh, dtype=jnp.float64),
                jnp.linspace(-0.15, 0.10, n_mesh, dtype=jnp.float64),
            ],
            axis=1,
        )
        maps[name] = {"indices": indices, "data": data}
    return maps


def test_static_ohm_b_spatial_terms_reduced_matches_materialized_projection() -> None:
    n_phi = 5
    n_species = 2
    n_mesh = 7
    n_vp = 5
    n_mu = 4
    vp = jnp.linspace(-1.1, 1.3, n_vp, dtype=jnp.float64)
    mu = jnp.linspace(0.15, 0.85, n_mu, dtype=jnp.float64)
    vp_weights = jnp.linspace(0.6, 1.0, n_vp, dtype=jnp.float64)
    mu_weights = jnp.linspace(0.8, 1.2, n_mu, dtype=jnp.float64)
    abs_b = jnp.linspace(1.1, 1.5, n_mesh, dtype=jnp.float64)
    curl = jnp.linspace(-0.025, 0.045, n_mesh, dtype=jnp.float64)
    y_prefac = {
        "cd_mm": jnp.linspace(-0.20, -0.10, n_mesh, dtype=jnp.float64),
        "cd_m": jnp.linspace(-0.55, -0.35, n_mesh, dtype=jnp.float64),
        "cd_o": jnp.linspace(0.02, 0.05, n_mesh, dtype=jnp.float64),
        "cd_p": jnp.linspace(0.35, 0.55, n_mesh, dtype=jnp.float64),
        "cd_pp": jnp.linspace(0.10, 0.20, n_mesh, dtype=jnp.float64),
        "hyp_mm": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "hyp_m": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "hyp_o": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "hyp_p": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "hyp_pp": jnp.zeros((n_mesh,), dtype=jnp.float64),
    }
    species_params = jnp.asarray(
        [
            [2.0, 1.0, 1.2, 0.25, 0.15],
            [1.5, -1.0, 0.85, -0.18, 0.10],
        ],
        dtype=jnp.float64,
    )
    rho_over_l = jnp.asarray(0.11, dtype=jnp.float64)
    prefac_bps = jnp.sqrt(2.0 * species_params[:, 0] * species_params[:, 2]) * rho_over_l / species_params[:, 1]
    b_prefactors = jnp.asarray([0.7, -0.45], dtype=jnp.float64)

    class _Static:
        static_species_params = species_params
        static_prefactors = {
            "rho_over_l": rho_over_l,
            "prefac_cd_xz": jnp.asarray(0.37, dtype=jnp.float64),
            "prefac_h2": jnp.asarray(0.08, dtype=jnp.float64),
            "prefac_hyp_xz": jnp.asarray(0.0, dtype=jnp.float64),
            "prefac_hyp_vp": jnp.asarray(0.0, dtype=jnp.float64),
            "prefac_arakawa": jnp.asarray(0.0, dtype=jnp.float64),
        }
        static_arrays = {
            "neighbor": _ring_neighbor(n_mesh),
            "maps": _two_point_maps(n_mesh),
            "y_prefac": y_prefac,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "inv_g": jnp.linspace(0.85, 1.15, n_mesh, dtype=jnp.float64),
            "gyx": jnp.linspace(-0.18, 0.16, n_mesh, dtype=jnp.float64),
            "gyz": jnp.linspace(0.12, -0.14, n_mesh, dtype=jnp.float64),
            "dabs_bdx": jnp.linspace(0.08, 0.22, n_mesh, dtype=jnp.float64),
            "dabs_bdy": jnp.linspace(-0.10, 0.16, n_mesh, dtype=jnp.float64),
            "dabs_bdz": jnp.linspace(0.20, -0.06, n_mesh, dtype=jnp.float64),
            "dgyxdy_over_g": jnp.linspace(-0.05, 0.04, n_mesh, dtype=jnp.float64),
            "dgyzdy_over_g": jnp.linspace(0.06, -0.03, n_mesh, dtype=jnp.float64),
            "dgyxdz_over_g": jnp.linspace(-0.025, 0.035, n_mesh, dtype=jnp.float64),
            "dgyzdx_over_g": jnp.linspace(0.045, -0.015, n_mesh, dtype=jnp.float64),
            "is_compute": jnp.linspace(0.7, 1.0, n_mesh, dtype=jnp.float64),
            "prefac_buffer": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
        }
        ohms_arrays = {
            "b_prefactors": b_prefactors,
            "prefac_bps": prefac_bps,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": static_arrays["is_compute"],
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    raw = np.arange(n_phi * n_species * n_mesh * n_vp * n_mu, dtype=np.float64)
    f = jnp.asarray(0.1 + 2.0e-3 * raw.reshape((n_phi, n_species, n_mesh, n_vp, n_mu)), dtype=jnp.float64)
    phi = jnp.asarray(
        np.sin(np.arange(n_phi * n_mesh, dtype=np.float64).reshape((n_phi, n_mesh)) * 0.11),
        dtype=jnp.float64,
    )
    apar = 0.2 * phi + jnp.linspace(-0.05, 0.04, n_mesh, dtype=jnp.float64)[None, :]
    bpar = -0.1 * phi + jnp.linspace(0.03, -0.02, n_mesh, dtype=jnp.float64)[None, :]
    static = _Static()

    actual_base, actual_curl = jax.jit(
        lambda f_arg: static_ohm_b_spatial_derivative_terms_reduced(f_arg, phi, apar, bpar, static)
    )(f)

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    expected_base = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    expected_curl = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    for species in range(n_species):
        mass, charge, temp_scaling, prefac_bpar, flutter = species_params[species]
        local_prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * rho_over_l / charge
        prefac_orth = rho_over_l / charge
        prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
        prefac_flutter_xyz = flutter * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        for phi_index in range(n_phi):
            field_terms = prepare_field_terms_toroidal(
                phi,
                apar,
                bpar,
                phi_index,
                static.static_arrays,
                static.static_prefactors,
                with_bpar=True,
                with_nlin_polarization=True,
            )
            for mu_index in range(n_mu):
                mu_value = mu[mu_index]
                grad_h_x = (
                    temp_scaling * mu_value * static.static_arrays["dabs_bdx"]
                    + charge * field_terms["dphidx"]
                    + mass * field_terms["dh2dx"]
                    + prefac_bpar * mu_value * field_terms["dbpdx"]
                )
                grad_h_y = (
                    temp_scaling * mu_value * static.static_arrays["dabs_bdy"]
                    + charge * field_terms["dphidy"]
                    + mass * field_terms["dh2dy"]
                    + prefac_bpar * mu_value * field_terms["dbpdy"]
                )
                grad_h_z = (
                    temp_scaling * mu_value * static.static_arrays["dabs_bdz"]
                    + charge * field_terms["dphidz"]
                    + mass * field_terms["dh2dz"]
                    + prefac_bpar * mu_value * field_terms["dbpdz"]
                )
                f_mu = f[phi_index, species, :, :, mu_index]
                dfdy, _hyp_y = y_first_hyper_toroidal(
                    f_mu,
                    f[:, species, :, :, mu_index],
                    static.static_arrays["maps"],
                    static.static_arrays["y_prefac"],
                    phi_index,
                    with_hyp_y=False,
                )
                dfdx, dfdz, _hyp_xz, _dif_xz = xz_distribution_stencils(
                    f_mu,
                    static.static_arrays["neighbor"],
                    static.static_prefactors["prefac_cd_xz"],
                    static.static_prefactors["prefac_hyp_xz"],
                    static.static_arrays["prefac_buffer"][:, None],
                    with_hyp_xz=False,
                    with_buffer_diffusion=False,
                )
                vp_row = vp[None, :]
                grad_h_y_flutter = grad_h_y[:, None] - prefac_flutter_xyz * field_terms["dady"][:, None] * vp_row
                pb = -dfdz * (
                    -mu_value * temp_scaling * static.static_arrays["dabs_bdx"][:, None]
                    + static.static_arrays["gyx"][:, None] * grad_h_y_flutter
                )
                pb = pb - dfdx * (
                    mu_value * temp_scaling * static.static_arrays["dabs_bdz"][:, None]
                    - static.static_arrays["gyz"][:, None] * grad_h_y_flutter
                )
                pb = pb - dfdy * (
                    -static.static_arrays["gyx"][:, None]
                    * (grad_h_z[:, None] - prefac_flutter_xyz * field_terms["dadz"][:, None] * vp_row)
                    + static.static_arrays["gyz"][:, None]
                    * (grad_h_x[:, None] - prefac_flutter_xyz * field_terms["dadx"][:, None] * vp_row)
                )
                bx_adv = pb * static.static_arrays["inv_g"][:, None] * prefac_orth
                bs_adv = -2.0 * prefac_par * static.static_arrays["abs_b"][:, None] * dfdy * vp_row
                bs_adv = bs_adv + 2.0 * prefac_orth * vp_row * vp_row * (
                    -static.static_arrays["dgyzdy_over_g"][:, None] * dfdx
                    + (
                        static.static_arrays["dgyzdx_over_g"] - static.static_arrays["dgyxdz_over_g"]
                    )[:, None]
                    * dfdy
                    + static.static_arrays["dgyxdy_over_g"][:, None] * dfdz
                )
                bs_adv = bs_adv * temp_scaling
                bps = static.static_arrays["abs_b"][:, None] + local_prefac_bps * static.static_arrays[
                    "curl_normb_y"
                ][:, None] * vp_row
                rhs = (bs_adv + bx_adv) / bps * static.static_arrays["is_compute"][:, None]
                expected_base = expected_base.at[phi_index].add(
                    b_prefactors[species] * jnp.einsum("mv,v->m", rhs, velocity_area_vp[:, mu_index])
                )
                expected_curl = expected_curl.at[phi_index].add(
                    b_prefactors[species]
                    * prefac_bps[species]
                    * jnp.einsum("mv,v->m", rhs, velocity_area_vp2[:, mu_index])
                )

    assert jnp.allclose(actual_base, expected_base, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(actual_curl, expected_curl, rtol=1.0e-10, atol=1.0e-10)
