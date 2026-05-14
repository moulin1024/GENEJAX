"""GENEX-style profile and initial distribution builders."""

from __future__ import annotations

import numpy as np

from .types import (
    EquilibriumMesh,
    NormalizationConfig,
    Profile,
    ProfileConfig,
    SineProfileConfig,
    SpeciesConfig,
    VelocityGrid,
)


def sine_profile_values(rho: np.ndarray, config: SineProfileConfig) -> np.ndarray:
    rho = np.asarray(rho, dtype=np.float64)
    rho_min = float(config.rho_min)
    rho_max = float(config.rho_max)
    amp_min = float(config.amp_min)
    amp_max = float(config.amp_max)
    if rho_max <= rho_min:
        raise ValueError("sine profile requires rho_max > rho_min")

    midpoint = 0.5 * (amp_max + amp_min)
    amplitude = amp_max - midpoint
    phase_scale = np.pi / (rho_max - rho_min)
    phase_shift = 0.5 * np.pi - phase_scale * rho_min
    transition = amplitude * np.sin(phase_scale * rho + phase_shift) + midpoint
    return np.where(rho >= rho_max, amp_min, np.where(rho <= rho_min, amp_max, transition))


def _profile_component(
    mesh: EquilibriumMesh,
    *,
    mode: str,
    uniform_value: float,
    sine_config: SineProfileConfig,
    gaussian_amplitude: float,
    r0: float | None,
    z0: float | None,
    width: float,
) -> np.ndarray:
    if mode == "uniform":
        return np.full(mesh.n_points, uniform_value, dtype=np.float64)
    if mode == "sine":
        return sine_profile_values(mesh.point_profile_rho, sine_config)
    if mode == "gaussian":
        center_r = float(np.mean(mesh.point_r) if r0 is None else r0)
        center_z = float(np.mean(mesh.point_z) if z0 is None else z0)
        sigma = float(width)
        if sigma <= 0.0:
            raise ValueError("gaussian profile width must be positive")
        radius2 = (mesh.point_r - center_r) ** 2 + (mesh.point_z - center_z) ** 2
        bump = np.exp(-radius2 / (2.0 * sigma * sigma))
        return uniform_value * (1.0 + gaussian_amplitude * bump)
    raise ValueError(f"unsupported profile type: {mode!r}")


def _profile_component_at_rho(
    rho: np.ndarray,
    mesh: EquilibriumMesh,
    *,
    mode: str,
    uniform_value: float,
    sine_config: SineProfileConfig,
    gaussian_amplitude: float,
    r0: float | None,
    z0: float | None,
    width: float,
) -> np.ndarray:
    if mode == "uniform":
        return np.full_like(rho, uniform_value, dtype=np.float64)
    if mode == "sine":
        return sine_profile_values(rho, sine_config)
    if mode == "gaussian":
        return _profile_component(
            mesh,
            mode=mode,
            uniform_value=uniform_value,
            sine_config=sine_config,
            gaussian_amplitude=gaussian_amplitude,
            r0=r0,
            z0=z0,
            width=width,
        )[None, :, None, None]
    raise ValueError(f"unsupported profile type: {mode!r}")


def build_profile(mesh: EquilibriumMesh, config: ProfileConfig) -> Profile:
    density_mode = config.density_type or config.type
    temperature_mode = config.temperature_type or config.type
    density = _profile_component(
        mesh,
        mode=density_mode,
        uniform_value=config.density,
        sine_config=config.density_sine,
        gaussian_amplitude=config.density_amplitude,
        r0=config.r0,
        z0=config.z0,
        width=config.width,
    )
    temperature = _profile_component(
        mesh,
        mode=temperature_mode,
        uniform_value=config.temperature,
        sine_config=config.temperature_sine,
        gaussian_amplitude=config.temperature_amplitude,
        r0=config.r0,
        z0=config.z0,
        width=config.width,
    )
    return Profile(density=density, temperature=temperature)


def build_canonical_rho(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: SpeciesConfig,
    normalization: NormalizationConfig,
) -> np.ndarray:
    canonical_meta = mesh.metadata.get("canonical_rho", {})
    if not bool(canonical_meta.get("available", False)):
        raise ValueError("canonical_rho requested, but equilibrium_domain.h5 does not contain canonical metadata")
    if not np.all(np.isfinite(mesh.point_psi_norm)):
        raise ValueError("canonical_rho requested, but equilibrium_domain.h5 does not contain psi_norm")

    charge = float(species.charge)
    if charge == 0.0:
        raise ValueError("canonical_rho requires non-zero species charge")
    mass = float(species.mass)
    temp_scaling = float(species.temp_scaling)
    if mass <= 0.0 or temp_scaling <= 0.0:
        raise ValueError("canonical_rho requires positive species mass and temp_scaling")

    vp = velocity_grid.vp[None, None, :, None]
    mu = velocity_grid.mu[None, None, None, :]
    abs_b = mesh.point_absB[None, :, None, None]
    abs_b_max = float(canonical_meta["absB_max"])
    energy_diff = vp * vp + mu * (abs_b - abs_b_max)
    vp_bar = np.sign(vp) * np.sqrt(np.maximum(energy_diff, 0.0))
    prefac = normalization.rho_ref / normalization.l_ref / charge * np.sqrt(2.0 * mass * temp_scaling)
    psi_corr = prefac * (mesh.point_normb_tor_times_r[None, :, None, None] * vp - vp_bar)
    psi_c = mesh.point_psi_norm[None, :, None, None] + psi_corr
    psi_lo = float(canonical_meta["psi_lo"])
    psi_up = float(canonical_meta["psi_up"])
    rho2 = (psi_c - psi_lo) / (psi_up - psi_lo)
    rho = np.sqrt(np.maximum(rho2, 0.0))

    outside = mesh.point_profile_rho == 1.0
    if np.any(outside):
        rho[:, outside, :, :] = 1.0
    return rho


def profile_values_at_rho(mesh: EquilibriumMesh, config: ProfileConfig, rho: np.ndarray) -> Profile:
    density_mode = config.density_type or config.type
    temperature_mode = config.temperature_type or config.type
    density = _profile_component_at_rho(
        rho,
        mesh,
        mode=density_mode,
        uniform_value=config.density,
        sine_config=config.density_sine,
        gaussian_amplitude=config.density_amplitude,
        r0=config.r0,
        z0=config.z0,
        width=config.width,
    )
    temperature = _profile_component_at_rho(
        rho,
        mesh,
        mode=temperature_mode,
        uniform_value=config.temperature,
        sine_config=config.temperature_sine,
        gaussian_amplitude=config.temperature_amplitude,
        r0=config.r0,
        z0=config.z0,
        width=config.width,
    )
    return Profile(density=density, temperature=temperature)


def maxwellian_distribution(
    profile: Profile,
    species: SpeciesConfig,
    velocity_grid: VelocityGrid,
    n_phi: int,
    point_absB: np.ndarray,
) -> np.ndarray:
    if species.dist_initial not in {"maxwellian", "maxw"}:
        raise ValueError(f"unsupported dist_initial: {species.dist_initial!r}")

    temp_scaling = float(species.temp_scaling)
    if temp_scaling <= 0.0:
        raise ValueError("species temp_scaling must be positive")
    temperature = np.maximum(profile.temperature / temp_scaling, 1.0e-300)

    vp2 = velocity_grid.vp[None, None, None, :, None] ** 2
    mu_b = point_absB[None, None, :, None, None] * velocity_grid.mu[None, None, None, None, :]
    if temperature.ndim == 1:
        temp = temperature[None, None, :, None, None]
        dens = profile.density[None, None, :, None, None]
    else:
        temp = temperature[None, :, :, :, :]
        dens = profile.density[None, :, :, :, :]

    norm = dens * (np.pi * temp) ** -1.5
    f = norm * np.exp(-(mu_b + vp2) / temp)
    if f.shape[1] == 1:
        return np.repeat(f, n_phi, axis=1)
    return f


def build_canonical_rho_all_species(
    mesh: EquilibriumMesh,
    velocity_grid: VelocityGrid,
    species: tuple[SpeciesConfig, ...],
    normalization: NormalizationConfig,
    use_canonical_maxw: bool,
) -> np.ndarray | None:
    if not use_canonical_maxw:
        return None
    return np.stack(
        [build_canonical_rho(mesh, velocity_grid, sp, normalization)[0] for sp in species],
        axis=0,
    )
