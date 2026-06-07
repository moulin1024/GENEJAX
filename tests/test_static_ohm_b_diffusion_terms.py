from __future__ import annotations

from jax import config

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from genejax.jax._stencils import xz_distribution_stencils, y_first_hyper_toroidal  # noqa: E402
from genejax.jax.operators import static_ohm_b_diffusion_terms_reduced  # noqa: E402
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
                jnp.asarray((base + shift + 3) % n_mesh, dtype=jnp.int32),
            ],
            axis=1,
        )
        data = jnp.stack(
            [
                jnp.linspace(0.20, 0.45, n_mesh, dtype=jnp.float64),
                jnp.linspace(-0.12, 0.08, n_mesh, dtype=jnp.float64),
            ],
            axis=1,
        )
        maps[name] = {"indices": indices, "data": data}
    return maps


def test_static_ohm_b_diffusion_terms_reduced_matches_materialized_projection() -> None:
    n_phi = 5
    n_species = 2
    n_mesh = 7
    n_vp = 5
    n_mu = 4
    vp = jnp.linspace(-1.25, 1.15, n_vp, dtype=jnp.float64)
    vp_weights = jnp.linspace(0.65, 1.05, n_vp, dtype=jnp.float64)
    mu_weights = jnp.linspace(0.75, 1.15, n_mu, dtype=jnp.float64)
    is_compute = jnp.linspace(0.7, 1.0, n_mesh, dtype=jnp.float64)
    y_prefac = {
        "cd_mm": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "cd_m": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "cd_o": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "cd_p": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "cd_pp": jnp.zeros((n_mesh,), dtype=jnp.float64),
        "hyp_mm": jnp.linspace(-0.04, -0.02, n_mesh, dtype=jnp.float64),
        "hyp_m": jnp.linspace(0.11, 0.16, n_mesh, dtype=jnp.float64),
        "hyp_o": jnp.linspace(-0.18, -0.13, n_mesh, dtype=jnp.float64),
        "hyp_p": jnp.linspace(0.09, 0.14, n_mesh, dtype=jnp.float64),
        "hyp_pp": jnp.linspace(-0.03, -0.01, n_mesh, dtype=jnp.float64),
    }
    species_params = jnp.asarray(
        [
            [2.0, 1.0, 1.1, 0.0, 0.0],
            [1.3, -1.0, 0.9, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    rho_over_l = jnp.asarray(0.12, dtype=jnp.float64)
    prefac_bps = jnp.sqrt(2.0 * species_params[:, 0] * species_params[:, 2]) * rho_over_l / species_params[:, 1]
    b_prefactors = jnp.asarray([0.8, -0.35], dtype=jnp.float64)

    class _Static:
        static_species_params = species_params
        static_prefactors = {
            "rho_over_l": rho_over_l,
            "prefac_cd_xz": jnp.asarray(0.0, dtype=jnp.float64),
            "prefac_hyp_xz": jnp.asarray(0.023, dtype=jnp.float64),
            "prefac_hyp_vp": jnp.asarray(0.0, dtype=jnp.float64),
            "prefac_arakawa": jnp.asarray(0.0, dtype=jnp.float64),
        }
        static_arrays = {
            "neighbor": _ring_neighbor(n_mesh),
            "maps": _two_point_maps(n_mesh),
            "y_prefac": y_prefac,
            "abs_b": jnp.linspace(1.0, 1.4, n_mesh, dtype=jnp.float64),
            "curl_normb_y": jnp.linspace(-0.04, 0.03, n_mesh, dtype=jnp.float64),
            "is_compute": is_compute,
            "prefac_buffer": jnp.linspace(0.015, 0.045, n_mesh, dtype=jnp.float64),
            "vp": vp,
        }
        ohms_arrays = {
            "b_prefactors": b_prefactors,
            "prefac_bps": prefac_bps,
            "abs_b": static_arrays["abs_b"],
            "curl_normb_y": static_arrays["curl_normb_y"],
            "is_compute": is_compute,
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    raw = np.arange(n_phi * n_species * n_mesh * n_vp * n_mu, dtype=np.float64)
    f = jnp.asarray(0.2 + 1.0e-3 * raw.reshape((n_phi, n_species, n_mesh, n_vp, n_mu)), dtype=jnp.float64)
    static = _Static()

    actual_base, actual_curl = jax.jit(lambda f_arg: static_ohm_b_diffusion_terms_reduced(f_arg, static))(f)

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    expected_base = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    expected_curl = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    for species in range(n_species):
        for phi_index in range(n_phi):
            for mu_index in range(n_mu):
                f_mu = f[phi_index, species, :, :, mu_index]
                _dfdx, _dfdz, hyp_xz, dif_xz = xz_distribution_stencils(
                    f_mu,
                    static.static_arrays["neighbor"],
                    static.static_prefactors["prefac_cd_xz"],
                    static.static_prefactors["prefac_hyp_xz"],
                    static.static_arrays["prefac_buffer"][:, None],
                    with_hyp_xz=True,
                    with_buffer_diffusion=True,
                )
                _dfdy, hyp_y = y_first_hyper_toroidal(
                    f_mu,
                    f[:, species, :, :, mu_index],
                    static.static_arrays["maps"],
                    static.static_arrays["y_prefac"],
                    phi_index,
                    with_hyp_y=True,
                )
                rhs = (hyp_xz + hyp_y + dif_xz) * is_compute[:, None]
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
