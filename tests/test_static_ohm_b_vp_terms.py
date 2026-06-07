from __future__ import annotations

from jax import config

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from genejax.jax.array_ops import centered_derivative_4th, hyperdiffusion_4th  # noqa: E402
from genejax.jax.operators import static_ohm_b_vp_terms_reduced  # noqa: E402
from genejax.numerics.velocity_space import (  # noqa: E402
    GYRO_VP_MOMENT_BASIS,
    make_velocity_quadrature,
    velocity_moment_weights,
)


def _identity_neighbor(n_mesh: int):
    identity = jnp.arange(n_mesh, dtype=jnp.int32)
    return {(ox, oz): identity for ox in range(-2, 3) for oz in range(-2, 3)}


def _zero_maps(n_mesh: int):
    return {
        name: {
            "indices": jnp.arange(n_mesh, dtype=jnp.int32)[:, None],
            "data": jnp.zeros((n_mesh, 1), dtype=jnp.float64),
        }
        for name in ("mm", "m", "p", "pp")
    }


def test_static_ohm_b_vp_terms_reduced_matches_materialized_projection() -> None:
    n_phi = 3
    n_species = 2
    n_mesh = 4
    n_vp = 6
    n_mu = 3
    vp = jnp.linspace(-1.2, 1.4, n_vp, dtype=jnp.float64)
    mu = jnp.linspace(0.2, 0.8, n_mu, dtype=jnp.float64)
    vp_weights = jnp.linspace(0.7, 1.1, n_vp, dtype=jnp.float64)
    mu_weights = jnp.linspace(0.9, 1.2, n_mu, dtype=jnp.float64)
    abs_b = jnp.linspace(1.0, 1.3, n_mesh, dtype=jnp.float64)
    curl = jnp.linspace(-0.03, 0.04, n_mesh, dtype=jnp.float64)
    dabs_bdy = jnp.linspace(0.2, 0.5, n_mesh, dtype=jnp.float64)
    species_params = jnp.asarray(
        [
            [2.0, 1.0, 1.1, 0.0, 0.0],
            [1.0, -1.0, 0.9, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    rho_over_l = jnp.asarray(0.13, dtype=jnp.float64)
    prefac_bps = jnp.sqrt(2.0 * species_params[:, 0] * species_params[:, 2]) * rho_over_l / species_params[:, 1]
    b_prefactors = jnp.asarray([0.6, -0.4], dtype=jnp.float64)

    class _Static:
        static_species_params = species_params
        static_prefactors = {
            "rho_over_l": rho_over_l,
            "prefac_cd_xz": jnp.asarray(1.0, dtype=jnp.float64),
            "prefac_h2": jnp.asarray(0.0, dtype=jnp.float64),
            "prefac_cd_vp": jnp.asarray(1.0 / float(vp[1] - vp[0]), dtype=jnp.float64),
            "prefac_hyp_vp": jnp.asarray(0.027, dtype=jnp.float64),
        }
        static_arrays = {
            "neighbor": _identity_neighbor(n_mesh),
            "maps": _zero_maps(n_mesh),
            "y_prefac": {
                key: jnp.zeros((n_mesh,), dtype=jnp.float64)
                for key in ("cd_mm", "cd_m", "cd_o", "cd_p", "cd_pp", "hyp_mm", "hyp_m", "hyp_o", "hyp_p", "hyp_pp")
            },
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "inv_g": jnp.ones((n_mesh,), dtype=jnp.float64),
            "gyx": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "gyz": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dabs_bdx": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dabs_bdy": dabs_bdy,
            "dabs_bdz": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyxdy_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyzdy_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyxdz_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "dgyzdx_over_g": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_mesh,), dtype=jnp.float64),
            "prefac_buffer": jnp.zeros((n_mesh,), dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
        }
        ohms_arrays = {
            "b_prefactors": b_prefactors,
            "prefac_bps": prefac_bps,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": jnp.ones((n_mesh,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": vp_weights,
            "mu_weights": mu_weights,
        }

    raw = np.arange(n_phi * n_species * n_mesh * n_vp * n_mu, dtype=np.float64)
    f = jnp.asarray((0.2 + raw.reshape((n_phi, n_species, n_mesh, n_vp, n_mu)) * 1.0e-3), dtype=jnp.float64)
    fields = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    static = _Static()

    actual_base, actual_curl = jax.jit(
        lambda f_arg: static_ohm_b_vp_terms_reduced(f_arg, fields, fields, fields, static)
    )(f)

    quadrature = make_velocity_quadrature(vp, jnp.ones_like(mu_weights), vp_weights, mu_weights)
    velocity_area_vp = velocity_moment_weights(quadrature, GYRO_VP_MOMENT_BASIS)[0]
    velocity_area_vp2 = velocity_area_vp * vp[:, None]
    expected_base = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    expected_curl = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    for species in range(n_species):
        mass, charge, temp_scaling, _prefac_bpar, _flutter = species_params[species]
        local_prefac_bps = jnp.sqrt(2.0 * mass * temp_scaling) * rho_over_l / charge
        prefac_par = 1.0 / jnp.sqrt(2.0 * mass * temp_scaling)
        grad_h_y = temp_scaling * dabs_bdy[:, None] * mu[None, :]
        coeff = prefac_par * abs_b[:, None, None] * grad_h_y[:, None, :]
        bps = abs_b[:, None, None] + local_prefac_bps * curl[:, None, None] * vp[None, :, None]
        dfdvp = centered_derivative_4th(f[:, species], vp)
        hyp_vp = hyperdiffusion_4th(f[:, species], static.static_prefactors["prefac_hyp_vp"])
        rhs_vp = coeff[None, ...] * dfdvp / bps[None, ...] + hyp_vp
        expected_base = expected_base + b_prefactors[species] * jnp.einsum(
            "pmvl,vl->pm",
            rhs_vp,
            velocity_area_vp,
        )
        expected_curl = expected_curl + b_prefactors[species] * prefac_bps[species] * jnp.einsum(
            "pmvl,vl->pm",
            rhs_vp,
            velocity_area_vp2,
        )

    assert jnp.allclose(actual_base, expected_base, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(actual_curl, expected_curl, rtol=1.0e-10, atol=1.0e-10)
