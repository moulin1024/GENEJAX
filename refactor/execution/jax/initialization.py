"""JAX-native initialization for the runtime distribution."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from refactor.numerics.velocity_space import (
    MomentBasis,
    PLANE_SPECIES_MESH_VP_MU,
    make_velocity_quadrature,
    velocity_moments,
)
from .types import JaxStaticContext


_QUASINEUTRALITY_CORRECTION_BASIS = MomentBasis(
    vp_powers=(0, 1),
    mu_powers=(0, 0),
    include_gyro_angle=True,
)


def build_initial_distribution(static: JaxStaticContext):
    """Build profile Maxwellian distributions directly as a JAX array."""


    arrays = static.field_input_arrays
    init = static.initialization_arrays
    mass = arrays["mass"]
    charge = arrays["charge"]
    temp_scaling = arrays["temp_scaling"]
    abs_b = arrays["abs_b"]
    vp = arrays["vp"]
    mu = arrays["mu"]
    params = init["profile_params"]

    def species_body(index):
        rho = _profile_rho_for_species(index, static)
        density = _profile_values(params[index, 0:6], rho)
        temperature = _profile_values(params[index, 6:12], rho)
        temp = jnp.maximum(temperature / temp_scaling[index], 1.0e-300)
        kernel = vp[None, :, None] * vp[None, :, None] + abs_b[:, None, None] * mu[None, None, :]
        return density * (jnp.pi * temp) ** -1.5 * jnp.exp(-kernel / temp)

    n_sp = int(static.static_species_params.shape[0])
    f = jax.vmap(species_body)(jnp.arange(n_sp))
    f = _quasineutrality_correction(f, static)
    f = jnp.broadcast_to(f[None, ...], (static.n_phi,) + f.shape)
    if _uses_deterministic_initial_noise(static):
        f = _deterministic_noise_perturbation(f, static)
    return f


def _profile_rho_for_species(index, static: JaxStaticContext):

    arrays = static.field_input_arrays
    init = static.initialization_arrays
    if not static.config.use_canonical_maxw:
        return init["profile_rho"][:, None, None]
    vp = arrays["vp"]
    mu = arrays["mu"]
    charge = arrays["charge"][index]
    mass = arrays["mass"][index]
    temp_scaling = arrays["temp_scaling"][index]
    abs_b = arrays["abs_b"]
    energy_diff = vp[None, :, None] ** 2 + mu[None, None, :] * (
        abs_b[:, None, None] - init["abs_b_max"]
    )
    vp_bar = jnp.sign(vp)[None, :, None] * jnp.sqrt(jnp.maximum(energy_diff, 0.0))
    prefac = init["rho_over_l"] / charge * jnp.sqrt(2.0 * mass * temp_scaling)
    psi_corr = prefac * (
        init["normb_tor_times_r"][:, None, None] * vp[None, :, None]
        - vp_bar
    )
    psi_c = init["psi"][:, None, None] + psi_corr
    rho2 = (psi_c - init["psi_lo"]) / (init["psi_up"] - init["psi_lo"])
    rho = jnp.sqrt(jnp.maximum(rho2, 0.0))
    return jnp.where(init["is_core"][:, None, None] == 0.0, 1.0, rho)


def _uses_deterministic_initial_noise(static: JaxStaticContext) -> bool:
    perturbation = str(static.config.initial_perturbation).strip().lower()
    return perturbation in {"deterministic_noise", "noise"}


def _profile_values(params, rho):

    profile_type, uniform, rho_min, rho_max, amp_min, amp_max = params
    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = jnp.pi / (rho_max - rho_min)
    phase_shift = 0.5 * jnp.pi - phase_scale * rho_min
    transition = amplitude * jnp.sin(phase_scale * rho + phase_shift) + midpoint
    sine_values = jnp.where(rho >= rho_max, amp_min, jnp.where(rho <= rho_min, amp_max, transition))
    uniform_values = jnp.full_like(rho, uniform)
    return jnp.where(profile_type == 0.0, uniform_values, sine_values)


def _quasineutrality_correction(f, static: JaxStaticContext):

    arrays = static.field_input_arrays
    charge = static.field_input_arrays["charge"]
    abs_b = arrays["abs_b"]
    curl_normb_y = arrays["curl_normb_y"]
    prefac_bps = arrays["prefac_bps"]
    quadrature = make_velocity_quadrature(
        arrays["vp"],
        arrays["mu"],
        arrays["vp_weights"],
        arrays["mu_weights"],
    )
    moments = velocity_moments(
        f,
        quadrature,
        _QUASINEUTRALITY_CORRECTION_BASIS,
        layout=PLANE_SPECIES_MESH_VP_MU,
    )
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    charge_moment = (
        abs_b[None, :] * moment_0
        + prefac_bps[:, None] * curl_normb_y[None, :] * moment_vp
    ) * jnp.abs(charge[:, None])
    electron_mask = charge == -1.0
    ion_charge_density = jnp.sum(jnp.where(electron_mask[:, None], 0.0, charge_moment), axis=0)
    electron_charge_density = jnp.sum(jnp.where(electron_mask[:, None], charge_moment, 0.0), axis=0)
    ratio = jnp.where(
        electron_charge_density > jnp.finfo(jnp.float64).eps,
        ion_charge_density / electron_charge_density,
        1.0,
    )
    return jnp.where(electron_mask[:, None, None, None], f * ratio[None, :, None, None], f)


def _deterministic_noise_perturbation(f, static: JaxStaticContext):
    """Apply the GENEX/audit deterministic perturbation convention.

    The integer hash intentionally mirrors ``tools/init_audit/fortran_init_audit.f90``:
    ``random_int = modulo(key * 1103515245 + 12345, 2**31)`` and the multiplier
    is ``1 + noise_level * random_int / 2**31``.  All indices are 1-based to
    match the Fortran loops.
    """


    noise_level = float(static.config.noise_level)
    if noise_level == 0.0:
        return f

    n_phi, n_sp, n_mesh, n_vp, n_mu = f.shape
    seed = jnp.asarray(int(static.config.noise_seed), dtype=jnp.int64)
    species = jnp.arange(1, n_sp + 1, dtype=jnp.int64)[None, :, None, None, None]
    phi = jnp.arange(1, n_phi + 1, dtype=jnp.int64)[:, None, None, None, None]
    point = jnp.arange(1, n_mesh + 1, dtype=jnp.int64)[None, None, :, None, None]
    vp = jnp.arange(1, n_vp + 1, dtype=jnp.int64)[None, None, None, :, None]
    mu = jnp.arange(1, n_mu + 1, dtype=jnp.int64)[None, None, None, None, :]
    key = seed + species * 1000003 + phi * 10007 + point * 101 + vp * 17 + mu
    random_int = jnp.mod(key * 1103515245 + 12345, 2147483648)
    noise = random_int.astype(jnp.float64) / jnp.asarray(2147483648.0, dtype=jnp.float64)

    mask = static.field_input_arrays["is_compute"][None, None, :, None, None]
    factor = 1.0 + jnp.asarray(noise_level, dtype=jnp.float64) * noise * mask
    return f * factor
