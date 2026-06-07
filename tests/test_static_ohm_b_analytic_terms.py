from __future__ import annotations

from jax import config

config.update("jax_enable_x64", True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from genejax.jax.operators import (  # noqa: E402
    static_ohm_b_analytic_terms_reduced,
    static_ohm_b_arakawa_terms_reduced,
    static_ohm_b_diffusion_terms_reduced,
    static_ohm_b_spatial_derivative_terms_reduced,
    static_ohm_b_vp_terms_reduced,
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
        maps[name] = {
            "indices": jnp.stack(
                [
                    jnp.asarray((base + shift) % n_mesh, dtype=jnp.int32),
                    jnp.asarray((base + shift + 2) % n_mesh, dtype=jnp.int32),
                ],
                axis=1,
            ),
            "data": jnp.stack(
                [
                    jnp.linspace(0.20, 0.45, n_mesh, dtype=jnp.float64),
                    jnp.linspace(-0.10, 0.12, n_mesh, dtype=jnp.float64),
                ],
                axis=1,
            ),
        }
    return maps


def test_static_ohm_b_analytic_terms_reduced_combines_all_blocks() -> None:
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
    is_compute = jnp.asarray([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=jnp.float64)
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
        "cd_mm": jnp.linspace(-0.20, -0.10, n_mesh, dtype=jnp.float64),
        "cd_m": jnp.linspace(-0.55, -0.35, n_mesh, dtype=jnp.float64),
        "cd_o": jnp.linspace(0.02, 0.05, n_mesh, dtype=jnp.float64),
        "cd_p": jnp.linspace(0.35, 0.55, n_mesh, dtype=jnp.float64),
        "cd_pp": jnp.linspace(0.10, 0.20, n_mesh, dtype=jnp.float64),
        "hyp_mm": jnp.linspace(-0.04, -0.02, n_mesh, dtype=jnp.float64),
        "hyp_m": jnp.linspace(0.11, 0.16, n_mesh, dtype=jnp.float64),
        "hyp_o": jnp.linspace(-0.18, -0.13, n_mesh, dtype=jnp.float64),
        "hyp_p": jnp.linspace(0.09, 0.14, n_mesh, dtype=jnp.float64),
        "hyp_pp": jnp.linspace(-0.03, -0.01, n_mesh, dtype=jnp.float64),
    }

    class _Static:
        static_species_params = species_params
        static_prefactors = {
            "rho_over_l": rho_over_l,
            "prefac_cd_xz": jnp.asarray(0.31, dtype=jnp.float64),
            "prefac_cd_vp": jnp.asarray(1.0 / float(vp[1] - vp[0]), dtype=jnp.float64),
            "prefac_h2": jnp.asarray(0.07, dtype=jnp.float64),
            "prefac_hyp_xz": jnp.asarray(0.023, dtype=jnp.float64),
            "prefac_hyp_vp": jnp.asarray(0.017, dtype=jnp.float64),
            "prefac_arakawa": jnp.asarray(0.19, dtype=jnp.float64),
        }
        static_arrays = {
            "neighbor": _ring_neighbor(n_mesh),
            "maps": _two_point_maps(n_mesh),
            "y_prefac": y_prefac,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "inv_g": jnp.linspace(0.9, 1.2, n_mesh, dtype=jnp.float64),
            "gyx": jnp.linspace(-0.18, 0.16, n_mesh, dtype=jnp.float64),
            "gyz": jnp.linspace(0.12, -0.14, n_mesh, dtype=jnp.float64),
            "dabs_bdx": jnp.linspace(0.08, 0.22, n_mesh, dtype=jnp.float64),
            "dabs_bdy": jnp.linspace(-0.10, 0.16, n_mesh, dtype=jnp.float64),
            "dabs_bdz": jnp.linspace(0.20, -0.06, n_mesh, dtype=jnp.float64),
            "dgyxdy_over_g": jnp.linspace(-0.05, 0.04, n_mesh, dtype=jnp.float64),
            "dgyzdy_over_g": jnp.linspace(0.06, -0.03, n_mesh, dtype=jnp.float64),
            "dgyxdz_over_g": jnp.linspace(-0.025, 0.035, n_mesh, dtype=jnp.float64),
            "dgyzdx_over_g": jnp.linspace(0.045, -0.015, n_mesh, dtype=jnp.float64),
            "is_compute": is_compute,
            "prefac_buffer": jnp.linspace(0.015, 0.045, n_mesh, dtype=jnp.float64),
            "vp": vp,
            "mu": mu,
        }
        ohms_arrays = {
            "b_prefactors": b_prefactors,
            "prefac_bps": prefac_bps,
            "abs_b": abs_b,
            "curl_normb_y": curl,
            "is_compute": is_compute,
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

    actual = jax.jit(lambda f_arg: static_ohm_b_analytic_terms_reduced(f_arg, phi, apar, bpar, static))(f)

    blocks = [
        static_ohm_b_vp_terms_reduced(f, phi, apar, bpar, static),
        static_ohm_b_spatial_derivative_terms_reduced(f, phi, apar, bpar, static),
        static_ohm_b_diffusion_terms_reduced(f, static),
        static_ohm_b_arakawa_terms_reduced(f, phi, apar, bpar, static),
    ]
    b_base = sum(block[0] for block in blocks)
    b_curl = sum(block[1] for block in blocks)
    expected = abs_b[None, :] * b_base + curl[None, :] * b_curl
    expected = jnp.where(is_compute[None, :] == 1.0, expected, 0.0)

    assert jnp.allclose(actual, expected, rtol=1.0e-10, atol=1.0e-10)
