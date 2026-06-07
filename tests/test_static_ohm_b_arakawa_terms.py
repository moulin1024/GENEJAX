from __future__ import annotations

from jax import config

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from genejax.jax._stencils import arakawa  # noqa: E402
from genejax.jax.operators import static_ohm_b_arakawa_terms_reduced  # noqa: E402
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
                jnp.linspace(0.18, 0.50, n_mesh, dtype=jnp.float64),
                jnp.linspace(-0.10, 0.12, n_mesh, dtype=jnp.float64),
            ],
            axis=1,
        )
        maps[name] = {"indices": indices, "data": data}
    return maps


def test_static_ohm_b_arakawa_terms_reduced_matches_materialized_projection() -> None:
    n_phi = 5
    n_species = 2
    n_mesh = 7
    n_vp = 5
    n_mu = 4
    vp = jnp.linspace(-1.2, 1.4, n_vp, dtype=jnp.float64)
    mu = jnp.linspace(0.2, 0.9, n_mu, dtype=jnp.float64)
    vp_weights = jnp.linspace(0.7, 1.1, n_vp, dtype=jnp.float64)
    mu_weights = jnp.linspace(0.85, 1.15, n_mu, dtype=jnp.float64)
    abs_b = jnp.linspace(1.05, 1.45, n_mesh, dtype=jnp.float64)
    curl = jnp.linspace(-0.035, 0.045, n_mesh, dtype=jnp.float64)
    species_params = jnp.asarray(
        [
            [2.0, 1.0, 1.15, 0.28, 0.20],
            [1.4, -1.0, 0.90, -0.16, 0.12],
        ],
        dtype=jnp.float64,
    )
    rho_over_l = jnp.asarray(0.10, dtype=jnp.float64)
    prefac_bps = jnp.sqrt(2.0 * species_params[:, 0] * species_params[:, 2]) * rho_over_l / species_params[:, 1]
    b_prefactors = jnp.asarray([0.65, -0.42], dtype=jnp.float64)
    y_prefac = {
        key: jnp.zeros((n_mesh,), dtype=jnp.float64)
        for key in ("cd_mm", "cd_m", "cd_o", "cd_p", "cd_pp", "hyp_mm", "hyp_m", "hyp_o", "hyp_p", "hyp_pp")
    }

    class _Static:
        static_species_params = species_params
        static_prefactors = {
            "rho_over_l": rho_over_l,
            "prefac_cd_xz": jnp.asarray(0.31, dtype=jnp.float64),
            "prefac_h2": jnp.asarray(0.07, dtype=jnp.float64),
            "prefac_arakawa": jnp.asarray(0.19, dtype=jnp.float64),
        }
        static_arrays = {
            "neighbor": _ring_neighbor(n_mesh),
            "maps": _two_point_maps(n_mesh),
            "y_prefac": y_prefac,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "inv_g": jnp.linspace(0.9, 1.2, n_mesh, dtype=jnp.float64),
            "gyx": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "gyz": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dabs_bdx": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dabs_bdy": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dabs_bdz": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyxdy_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyzdy_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyxdz_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyzdx_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "is_compute": jnp.linspace(0.75, 1.0, n_mesh, dtype=jnp.float64),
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
    f = jnp.asarray(0.15 + 1.5e-3 * raw.reshape((n_phi, n_species, n_mesh, n_vp, n_mu)), dtype=jnp.float64)
    phi = jnp.asarray(
        np.cos(np.arange(n_phi * n_mesh, dtype=np.float64).reshape((n_phi, n_mesh)) * 0.13),
        dtype=jnp.float64,
    )
    apar = 0.3 * phi + jnp.linspace(-0.02, 0.05, n_mesh, dtype=jnp.float64)[None, :]
    bpar = -0.15 * phi + jnp.linspace(0.04, -0.03, n_mesh, dtype=jnp.float64)[None, :]
    static = _Static()

    actual_base, actual_curl = jax.jit(
        lambda f_arg: static_ohm_b_arakawa_terms_reduced(f_arg, phi, apar, bpar, static)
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
                zeta_base = (
                    charge * phi[phi_index, :, None]
                    - prefac_flutter_xyz * apar[phi_index, :, None] * vp[None, :]
                    + mass * field_terms["h2"][:, None]
                    + prefac_bpar * mu_value * bpar[phi_index, :, None]
                )
                bracket = arakawa(zeta_base, f[phi_index, species, :, :, mu_index], static.static_arrays["neighbor"])
                pb = static.static_prefactors["prefac_arakawa"] * bracket
                bx_adv = pb * static.static_arrays["inv_g"][:, None] * prefac_orth
                bps = abs_b[:, None] + local_prefac_bps * curl[:, None] * vp[None, :]
                rhs = bx_adv / bps * static.static_arrays["is_compute"][:, None]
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
