"""JAX backend for computationally intensive Vlasov initialization kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .types import (
    EquilibriumMesh,
    DeviceStateVector,
    InitialConditionConfig,
    NormalizationConfig,
    PhiGrid,
    Profile,
    ProfileConfig,
    SpeciesConfig,
    StateVector,
    VelocityGrid,
)

jax.config.update("jax_enable_x64", True)


def _profile_mode(config: ProfileConfig, *, density: bool) -> str:
    return (config.density_type if density else config.temperature_type) or config.type


def _sine_values(rho: jax.Array, rho_min: jax.Array, rho_max: jax.Array, amp_min: jax.Array, amp_max: jax.Array) -> jax.Array:
    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = jnp.pi / (rho_max - rho_min)
    phase_shift = 0.5 * jnp.pi - phase_scale * rho_min
    transition = amplitude * jnp.sin(phase_scale * rho + phase_shift) + midpoint
    return jnp.where(rho >= rho_max, amp_min, jnp.where(rho <= rho_min, amp_max, transition))


def _species_profile_at_rho(rho: jax.Array, species: tuple[SpeciesConfig, ...], *, density: bool) -> jax.Array:
    values: list[jax.Array] = []
    for sp in species:
        profile = sp.profile
        mode = _profile_mode(profile, density=density)
        if mode == "uniform":
            value = float(profile.density if density else profile.temperature)
            values.append(jnp.full_like(rho[0], value))
            continue
        if mode != "sine":
            raise ValueError(f"JAX initialization backend supports uniform/sine profiles, got {mode!r}")
        sine = profile.density_sine if density else profile.temperature_sine
        values.append(
            _sine_values(
                rho[len(values)],
                jnp.asarray(float(sine.rho_min), dtype=jnp.float64),
                jnp.asarray(float(sine.rho_max), dtype=jnp.float64),
                jnp.asarray(float(sine.amp_min), dtype=jnp.float64),
                jnp.asarray(float(sine.amp_max), dtype=jnp.float64),
            )
        )
    return jnp.stack(values, axis=0)


def _base_profiles(mesh: EquilibriumMesh, species: tuple[SpeciesConfig, ...]) -> tuple[jax.Array, jax.Array]:
    rho = jnp.asarray(mesh.point_profile_rho, dtype=jnp.float64)
    rho_sp = jnp.broadcast_to(rho[None, :], (len(species), mesh.n_points))
    return (
        _species_profile_at_rho(rho_sp, species, density=True),
        _species_profile_at_rho(rho_sp, species, density=False),
    )


def canonical_rho_all_species_jax(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
    use_canonical_maxw: bool,
) -> np.ndarray | None:
    if not use_canonical_maxw:
        return None
    return np.asarray(
        _canonical_rho_all_species_device(mesh, velocity_grid, species, normalization),
        dtype=np.float64,
    )


def canonical_rho_all_species_device_jax(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
    use_canonical_maxw: bool,
) -> jax.Array | None:
    if not use_canonical_maxw:
        return None
    return _canonical_rho_all_species_device(mesh, velocity_grid, species, normalization)


def _canonical_rho_all_species_device(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
) -> jax.Array:
    canonical_meta = mesh.metadata.get("canonical_rho", {})
    if not bool(canonical_meta.get("available", False)):
        raise ValueError("canonical_rho requested, but equilibrium_domain.h5 does not contain canonical metadata")
    if any(float(sp.charge) == 0.0 for sp in species):
        raise ValueError("canonical_rho requires non-zero species charge")

    charges = jnp.asarray([float(sp.charge) for sp in species], dtype=jnp.float64)
    masses = jnp.asarray([float(sp.mass) for sp in species], dtype=jnp.float64)
    temp_scalings = jnp.asarray([float(sp.temp_scaling) for sp in species], dtype=jnp.float64)

    vp = jnp.asarray(velocity_grid.vp, dtype=jnp.float64)
    mu = jnp.asarray(velocity_grid.mu, dtype=jnp.float64)
    abs_b = jnp.asarray(mesh.point_absB, dtype=jnp.float64)
    psi_norm = jnp.asarray(mesh.point_psi_norm, dtype=jnp.float64)
    normb_tor_times_r = jnp.asarray(mesh.point_normb_tor_times_r, dtype=jnp.float64)
    profile_rho = jnp.asarray(mesh.point_profile_rho, dtype=jnp.float64)

    energy_diff = vp[None, :, None] ** 2 + mu[None, None, :] * (abs_b[:, None, None] - float(canonical_meta["absB_max"]))
    vp_bar = jnp.sign(vp)[None, :, None] * jnp.sqrt(jnp.maximum(energy_diff, 0.0))
    prefac = (
        float(normalization.rho_ref)
        / float(normalization.l_ref)
        / charges
        * jnp.sqrt(2.0 * masses * temp_scalings)
    )
    psi_corr = prefac[:, None, None, None] * (normb_tor_times_r[None, :, None, None] * vp[None, None, :, None] - vp_bar[None, :, :, :])
    psi_c = psi_norm[None, :, None, None] + psi_corr
    rho2 = (psi_c - float(canonical_meta["psi_lo"])) / (float(canonical_meta["psi_up"]) - float(canonical_meta["psi_lo"]))
    rho = jnp.sqrt(jnp.maximum(rho2, 0.0))
    return jnp.where(profile_rho[None, :, None, None] == 1.0, 1.0, rho)


def _velocity_area_weights_device(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
) -> jax.Array:
    charges = jnp.asarray([float(sp.charge) for sp in species], dtype=jnp.float64)
    masses = jnp.asarray([float(sp.mass) for sp in species], dtype=jnp.float64)
    temp_scalings = jnp.asarray([float(sp.temp_scaling) for sp in species], dtype=jnp.float64)
    prefac_bps = (
        jnp.sqrt(2.0 * masses * temp_scalings)
        * float(normalization.rho_ref)
        / (charges * float(normalization.l_ref))
    )
    vp = jnp.asarray(velocity_grid.vp, dtype=jnp.float64)
    vpw = jnp.asarray(velocity_grid.vp_weights, dtype=jnp.float64)
    muw = jnp.asarray(velocity_grid.mu_weights, dtype=jnp.float64)
    abs_b = jnp.asarray(mesh.point_absB, dtype=jnp.float64)
    curl_normb_y = jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64)
    bps = abs_b[None, :, None, None] + prefac_bps[:, None, None, None] * vp[None, None, :, None] * curl_normb_y[None, :, None, None]
    return vpw[None, None, :, None] * muw[None, None, None, :] * bps * jnp.pi


def _deterministic_noise_subset_device(
    shape: tuple[int, int, int, int, int],
    perturbed_points: np.ndarray,
    noise_level: float,
    seed: int,
) -> jax.Array:
    n_species, n_phi, _, n_vp, n_mu = shape
    species_i = jnp.arange(1, n_species + 1, dtype=jnp.int64)[:, None, None, None, None]
    phi_i = jnp.arange(1, n_phi + 1, dtype=jnp.int64)[None, :, None, None, None]
    point_i = (jnp.asarray(perturbed_points, dtype=jnp.int64) + 1)[None, None, :, None, None]
    vp_i = jnp.arange(1, n_vp + 1, dtype=jnp.int64)[None, None, None, :, None]
    mu_i = jnp.arange(1, n_mu + 1, dtype=jnp.int64)[None, None, None, None, :]
    key = (
        jnp.int64(seed)
        + species_i * jnp.int64(1_000_003)
        + phi_i * jnp.int64(10_007)
        + point_i * jnp.int64(101)
        + vp_i * jnp.int64(17)
        + mu_i
    )
    random_int = jnp.mod(key * jnp.int64(1_103_515_245) + jnp.int64(12_345), jnp.int64(2_147_483_648))
    random_unit = random_int.astype(jnp.float64) / 2_147_483_648.0
    return 1.0 + float(noise_level) * random_unit


def build_state_vector_device_jax(
    mesh: EquilibriumMesh,
    phi_grid: PhiGrid,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    profiles: tuple[Profile, ...],
    initial_condition: InitialConditionConfig,
    normalization: NormalizationConfig,
) -> StateVector:
    n_species = len(species)
    n_phi = phi_grid.phi.size
    n_points = mesh.n_points

    base_density, base_temperature = _base_profiles(mesh, species)
    if initial_condition.use_canonical_maxw:
        rho = _canonical_rho_all_species_device(mesh, velocity_grid, species, normalization)
    else:
        rho = jnp.broadcast_to(
            jnp.asarray(mesh.point_profile_rho, dtype=jnp.float64)[None, :, None, None],
            (n_species, n_points, velocity_grid.vp.size, velocity_grid.mu.size),
        )

    density_profile = _species_profile_at_rho(rho, species, density=True)
    temperature_profile = _species_profile_at_rho(rho, species, density=False)
    temp_scalings = jnp.asarray([float(sp.temp_scaling) for sp in species], dtype=jnp.float64)
    temp = jnp.maximum(temperature_profile / temp_scalings[:, None, None, None], 1.0e-300)
    vp2 = jnp.asarray(velocity_grid.vp, dtype=jnp.float64)[None, None, :, None] ** 2
    mu_b = jnp.asarray(mesh.point_absB, dtype=jnp.float64)[None, :, None, None] * jnp.asarray(velocity_grid.mu, dtype=jnp.float64)[None, None, None, :]
    distribution_base = density_profile * (jnp.pi * temp) ** -1.5 * jnp.exp(-(mu_b + vp2) / temp)

    area = _velocity_area_weights_device(mesh, velocity_grid, species, normalization)
    charges = jnp.asarray([float(sp.charge) for sp in species], dtype=jnp.float64)
    charge_moment = jnp.sum(distribution_base * area, axis=(2, 3)) * jnp.abs(charges)[:, None]
    electron_mask = charges == -1.0
    ion_charge_density = jnp.sum(jnp.where(electron_mask[:, None], 0.0, charge_moment), axis=0)
    electron_charge_density = jnp.sum(jnp.where(electron_mask[:, None], charge_moment, 0.0), axis=0)
    ratio = jnp.where(electron_charge_density > jnp.finfo(jnp.float64).eps, ion_charge_density / electron_charge_density, 1.0)
    distribution_base = jnp.where(electron_mask[:, None, None, None], distribution_base * ratio[None, :, None, None], distribution_base)
    distribution = jnp.broadcast_to(distribution_base[:, None, :, :, :], (n_species, n_phi, n_points, velocity_grid.vp.size, velocity_grid.mu.size))

    if initial_condition.initial_perturbation == "deterministic_noise":
        inner_points = jnp.asarray(mesh.inner_points, dtype=jnp.int32)
        noise_factors = _deterministic_noise_subset_device(
            distribution.shape,
            inner_points,
            float(initial_condition.noise_level),
            int(initial_condition.noise_seed),
        )
        distribution = distribution.at[:, :, inner_points, :, :].multiply(noise_factors)
    elif initial_condition.initial_perturbation == "noise":
        key = jax.random.PRNGKey(int(initial_condition.noise_seed))
        inner_points = jnp.asarray(mesh.inner_points, dtype=jnp.int32)
        random_shape = (n_species, n_phi, inner_points.size, velocity_grid.vp.size, velocity_grid.mu.size)
        random_unit = jax.random.uniform(key, random_shape, dtype=jnp.float64)
        distribution = distribution.at[:, :, inner_points, :, :].multiply(1.0 + float(initial_condition.noise_level) * random_unit)
    elif initial_condition.initial_perturbation != "none":
        raise ValueError(f"unsupported initial_perturbation: {initial_condition.initial_perturbation!r}")

    density = jnp.sum(distribution * area[:, None, :, :, :], axis=(3, 4))
    temperature = jnp.broadcast_to(base_temperature[:, None, :], (n_species, n_phi, n_points))

    return DeviceStateVector(
        distribution=distribution,
        density=density,
        temperature=temperature,
        electrostatic_potential=jnp.zeros((n_phi, n_points), dtype=jnp.float64),
        parallel_vector_potential=jnp.zeros((n_phi, n_points), dtype=jnp.float64),
        parallel_magnetic_perturbation=jnp.zeros((n_phi, n_points), dtype=jnp.float64),
        parallel_electric_field=jnp.zeros((n_phi, n_points), dtype=jnp.float64),
    )


def build_state_vector_device_jit_jax(
    mesh: EquilibriumMesh,
    phi_grid: PhiGrid,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    profiles: tuple[Profile, ...],
    initial_condition: InitialConditionConfig,
    normalization: NormalizationConfig,
) -> DeviceStateVector:
    """Build the device state as one compiled JAX program.

    The non-jitted builder is useful for simple debugging, but it dispatches a
    sequence of array programs. For the runtime path we want XLA to see the
    whole state construction so it can fuse elementwise work and reuse buffers.
    """

    def _kernel():
        state = build_state_vector_device_jax(
            mesh,
            phi_grid,
            velocity_grid,
            species,
            profiles,
            initial_condition,
            normalization,
        )
        return (
            state.distribution,
            state.density,
            state.temperature,
            state.electrostatic_potential,
            state.parallel_vector_potential,
            state.parallel_magnetic_perturbation,
            state.parallel_electric_field,
        )

    (
        distribution,
        density,
        temperature,
        electrostatic_potential,
        parallel_vector_potential,
        parallel_magnetic_perturbation,
        parallel_electric_field,
    ) = jax.jit(_kernel)()
    return DeviceStateVector(
        distribution=distribution,
        density=density,
        temperature=temperature,
        electrostatic_potential=electrostatic_potential,
        parallel_vector_potential=parallel_vector_potential,
        parallel_magnetic_perturbation=parallel_magnetic_perturbation,
        parallel_electric_field=parallel_electric_field,
    )


def build_state_vector_jax(
    mesh: EquilibriumMesh,
    phi_grid: PhiGrid,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    profiles: tuple[Profile, ...],
    initial_condition: InitialConditionConfig,
    normalization: NormalizationConfig,
) -> StateVector:
    state_device = build_state_vector_device_jax(
        mesh,
        phi_grid,
        velocity_grid,
        species,
        profiles,
        initial_condition,
        normalization,
    )
    distribution_np, density_np, temperature_np, electrostatic_np, parallel_np, parallel_magnetic_np, parallel_electric_np = jax.device_get(
        (
            state_device.distribution,
            state_device.density,
            state_device.temperature,
            state_device.electrostatic_potential,
            state_device.parallel_vector_potential,
            state_device.parallel_magnetic_perturbation,
            state_device.parallel_electric_field,
        )
    )
    return StateVector(
        distribution=np.asarray(distribution_np, dtype=np.float64),
        density=np.asarray(density_np, dtype=np.float64),
        temperature=np.asarray(temperature_np, dtype=np.float64),
        electrostatic_potential=np.asarray(electrostatic_np, dtype=np.float64),
        parallel_vector_potential=np.asarray(parallel_np, dtype=np.float64),
        parallel_magnetic_perturbation=np.asarray(parallel_magnetic_np, dtype=np.float64),
        parallel_electric_field=np.asarray(parallel_electric_np, dtype=np.float64),
    )
