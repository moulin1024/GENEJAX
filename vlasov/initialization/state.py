"""State-vector and RK4 allocation for Vlasov initialization."""

from __future__ import annotations

import numpy as np

from .profiles import build_canonical_rho, maxwellian_distribution, profile_values_at_rho
from .types import (
    EquilibriumMesh,
    InitialConditionConfig,
    NormalizationConfig,
    PhiGrid,
    Profile,
    RK4Timestep,
    SpeciesConfig,
    StateVector,
    TimestepConfig,
    VelocityGrid,
)


def build_state_vector(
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
    distribution = np.zeros(
        (n_species, n_phi, mesh.n_points, velocity_grid.vp.size, velocity_grid.mu.size),
        dtype=np.float64,
    )
    density = np.zeros((n_species, n_phi, mesh.n_points), dtype=np.float64)
    temperature = np.zeros_like(density)

    for s, (sp_cfg, profile) in enumerate(zip(species, profiles, strict=True)):
        dist_profile = profile
        if initial_condition.use_canonical_maxw:
            canonical = build_canonical_rho(mesh, velocity_grid, sp_cfg, normalization)
            dist_profile = profile_values_at_rho(mesh, sp_cfg.profile, canonical)
        distribution[s] = maxwellian_distribution(dist_profile, sp_cfg, velocity_grid, n_phi, mesh.point_absB)[0]
        density[s, :, :] = profile.density[None, :]
        temperature[s, :, :] = profile.temperature[None, :]

    state = StateVector(
        distribution=distribution,
        density=density,
        temperature=temperature,
        electrostatic_potential=np.zeros((n_phi, mesh.n_points), dtype=np.float64),
        parallel_vector_potential=np.zeros((n_phi, mesh.n_points), dtype=np.float64),
        parallel_magnetic_perturbation=np.zeros((n_phi, mesh.n_points), dtype=np.float64),
        parallel_electric_field=np.zeros((n_phi, mesh.n_points), dtype=np.float64),
    )
    apply_quasineutrality_correction(state, mesh, velocity_grid, species, normalization)
    recompute_density_moments(state, mesh, velocity_grid, species, normalization)
    return state


def velocity_area_weights(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: SpeciesConfig,
    normalization: NormalizationConfig | None = None,
) -> np.ndarray:
    if normalization is None:
        raise ValueError("GENEX non-spectral velocity area requires normalization for prefac_bps")
    prefac_bps = (
        np.sqrt(2.0 * float(species.mass) * float(species.temp_scaling))
        * float(normalization.rho_ref)
        / (float(species.charge) * float(normalization.l_ref))
    )
    bps = (
        mesh.point_absB[None, :, None, None]
        + prefac_bps
        * velocity_grid.vp[None, None, :, None]
        * mesh.point_curl_normb_y[None, :, None, None]
    )
    return (
        velocity_grid.vp_weights[None, None, :, None]
        * velocity_grid.mu_weights[None, None, None, :]
        * bps
        * np.pi
    )


def apply_quasineutrality_correction(
    state: StateVector,
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
) -> None:
    ion_charge_density = np.zeros((state.distribution.shape[1], mesh.n_points), dtype=np.float64)
    electron_charge_density = np.zeros_like(ion_charge_density)

    for s, sp_cfg in enumerate(species):
        area = velocity_area_weights(mesh, velocity_grid, sp_cfg, normalization)
        charge_moment = np.sum(state.distribution[s] * area, axis=(2, 3)) * abs(float(sp_cfg.charge))
        if float(sp_cfg.charge) == -1.0:
            electron_charge_density += charge_moment
        else:
            ion_charge_density += charge_moment

    electron_indices = [i for i, sp_cfg in enumerate(species) if float(sp_cfg.charge) == -1.0]
    if not electron_indices:
        return
    ratio = np.divide(
        ion_charge_density,
        electron_charge_density,
        out=np.ones_like(ion_charge_density),
        where=electron_charge_density > np.finfo(np.float64).eps,
    )
    for s in electron_indices:
        state.distribution[s] *= ratio[:, :, None, None]


def recompute_density_moments(
    state: StateVector,
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
) -> None:
    for s, sp_cfg in enumerate(species):
        area = velocity_area_weights(mesh, velocity_grid, sp_cfg, normalization)
        state.density[s] = np.sum(state.distribution[s] * area, axis=(2, 3))


def apply_initial_perturbation(
    state: StateVector,
    mesh: EquilibriumMesh,
    config: InitialConditionConfig,
) -> None:
    if config.initial_perturbation == "none":
        return
    if config.initial_perturbation not in {"noise", "deterministic_noise"}:
        raise ValueError(f"unsupported initial_perturbation: {config.initial_perturbation!r}")
    noise_level = float(config.noise_level)
    if noise_level == 0.0 or mesh.inner_points.size == 0:
        return
    if config.initial_perturbation == "deterministic_noise":
        state.distribution *= deterministic_noise_factors(
            state.distribution.shape,
            mesh.inner_points,
            noise_level=noise_level,
            seed=int(config.noise_seed),
        )
        return
    rng = np.random.default_rng(int(config.noise_seed))
    inner = mesh.inner_points
    shape = state.distribution[:, :, inner, :, :].shape
    state.distribution[:, :, inner, :, :] *= 1.0 + noise_level * rng.random(shape)


def deterministic_noise_factors(
    shape: tuple[int, int, int, int, int],
    perturbed_points: np.ndarray,
    *,
    noise_level: float,
    seed: int,
) -> np.ndarray:
    factors = np.ones(shape, dtype=np.float64)
    if noise_level == 0.0 or perturbed_points.size == 0:
        return factors

    n_species, n_phi, _, n_vp, n_mu = shape
    species_i = np.arange(1, n_species + 1, dtype=np.int64)[:, None, None, None, None]
    phi_i = np.arange(1, n_phi + 1, dtype=np.int64)[None, :, None, None, None]
    point_i = (np.asarray(perturbed_points, dtype=np.int64) + 1)[None, None, :, None, None]
    vp_i = np.arange(1, n_vp + 1, dtype=np.int64)[None, None, None, :, None]
    mu_i = np.arange(1, n_mu + 1, dtype=np.int64)[None, None, None, None, :]

    key = (
        np.int64(seed)
        + species_i * np.int64(1_000_003)
        + phi_i * np.int64(10_007)
        + point_i * np.int64(101)
        + vp_i * np.int64(17)
        + mu_i
    )
    random_int = np.mod(key * np.int64(1_103_515_245) + np.int64(12_345), np.int64(2_147_483_648))
    random_unit = random_int.astype(np.float64) / 2_147_483_648.0
    factors[:, :, perturbed_points, :, :] = 1.0 + float(noise_level) * random_unit
    return factors


def zero_like_state(state: StateVector) -> StateVector:
    return StateVector(
        distribution=np.zeros_like(state.distribution),
        density=np.zeros_like(state.density),
        temperature=np.zeros_like(state.temperature),
        electrostatic_potential=np.zeros_like(state.electrostatic_potential),
        parallel_vector_potential=np.zeros_like(state.parallel_vector_potential),
        parallel_magnetic_perturbation=np.zeros_like(state.parallel_magnetic_perturbation),
        parallel_electric_field=np.zeros_like(state.parallel_electric_field),
    )


def initialize_rk4(config: TimestepConfig, state: StateVector) -> RK4Timestep:
    if config.scheme != "rk4":
        raise ValueError("only rk4 timestep is supported in vlasov initialization")
    if config.dt <= 0.0:
        raise ValueError("dt must be positive")
    return RK4Timestep(
        dt=float(config.dt),
        nodes=np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float64),
        weights=np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=np.float64),
        state=state,
        initial_state=zero_like_state(state),
        increment=zero_like_state(state),
        k=zero_like_state(state),
    )
