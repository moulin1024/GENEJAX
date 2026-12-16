"""JAX-native functional runtime data structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NormalizationConfig:
    """Physical reference scales and derived plasma normalization factors."""

    l_ref: float
    b_ref: float
    t_ref: float
    n_ref: float
    m_ref: float = 1.0

    @property
    def rho_ref(self) -> float:
        c_ref = 9.787151386e3 * np.sqrt((self.t_ref * 1.0e3) / self.m_ref)
        return c_ref * self.m_ref / self.b_ref * 1.043968492e-8

    @property
    def beta_ref(self) -> float:
        return 403.0e-5 * self.n_ref * self.t_ref / (self.b_ref * self.b_ref)

    @property
    def coll_ref(self) -> float:
        return 2.7719928e-4 * self.l_ref * self.n_ref / (self.t_ref * self.t_ref)


@dataclass(frozen=True)
class GpuOffloadConfig:
    """Legacy GENEX parameter-file GPU offload settings retained for config parity."""

    use_gpu_offload: bool
    gpu_offload_backend: int
    use_parallax_gpu_offload: bool
    parallax_gpu_offload_backend: int
    use_parallax_gpu_data_explicit: bool


@dataclass(frozen=True)
class MeshConfig:
    """Spatial and velocity-space grid sizing and quadrature settings."""

    equilibrium_type: int
    spacing_rz: float
    n_points_phi: int
    n_points_vp: int
    n_points_mu: int
    n_points_sp: int
    length_vp: float
    length_mu: float
    quad_type_vp: str
    grid_type_mu: str
    n_levels: int
    int_order: int


@dataclass(frozen=True)
class NumericalEquilibriumConfig:
    """Numerical magnetic equilibrium NetCDF file and masking options."""

    equilibrium_case: str
    path_to_netcdf: Path
    flip_z: bool
    rhomin: float | None
    set_rhomin: bool
    set_exclusion_polygon: bool


@dataclass(frozen=True)
class SineProfileConfig:
    """Radial bounds and amplitudes for a sinusoidal background profile."""

    rho_min: float
    rho_max: float
    amp_min: float
    amp_max: float


@dataclass(frozen=True)
class ProfileConfig:
    """Background density and temperature profile configuration for a species."""

    density_type: str
    temperature_type: str
    density: float
    temperature: float
    density_sine: SineProfileConfig
    temperature_sine: SineProfileConfig


@dataclass(frozen=True)
class SpeciesConfig:
    """Physical parameters and initial distribution settings for one plasma species."""

    name: str
    mass: float
    charge: float
    temp_scaling: float = 1.0
    dist_initial_type: str = "maxw"
    is_isotropic: bool = True
    profile: ProfileConfig | None = None


@dataclass(frozen=True)
class TimeLoopConfig:
    """Time-stepping horizon, cadence, integrator choice, and restart settings."""

    dt: float
    n_timesteps: int
    steps_diagnostics: int
    steps_checkpoint: int
    time_stepping_scheme: str
    start_from_checkpoint: bool


@dataclass(frozen=True)
class GyrokineticSystemConfig:
    """Feature switches for electromagnetic flutter, nonlinear polarization, and B_parallel."""

    with_em_flutter: bool
    with_nlin_polarization: bool
    with_bpar: bool


@dataclass(frozen=True)
class NumericalSchemeConfig:
    """Hyperdiffusion coefficients and boundary/axis buffer-zone damping parameters."""

    hyp_y: float
    hyp_xz: float
    hyp_vp: float
    buf_zone_size: int
    buf_zone_strength: float
    buf_zone_size_axis: int
    buf_zone_strength_axis: float


@dataclass(frozen=True)
class CollisionConfig:
    """BGK collision operator model, relaxation mode, and moment floors."""

    coll_type: str
    relx_type: str
    dens_floor: float
    temp_floor: float


@dataclass(frozen=True)
class InitialConditionConfig:
    """Initial distribution perturbation mode, canonical Maxwellian switch, and noise seed."""

    initial_perturbation: str
    use_canonical_maxw: bool
    noise_level: float
    noise_seed: int


@dataclass(frozen=True)
class FieldSolveConfig:
    """Iterative field-solver tolerance and iteration-limit configuration."""

    smoother: str
    maxiter: int
    restol_zero: float


@dataclass(frozen=True)
class VelocityGrid:
    """Discretized (v_parallel, mu) coordinates and quadrature weights."""

    vp: np.ndarray
    mu: np.ndarray
    vp_weights: np.ndarray
    mu_weights: np.ndarray
    sqrt_mu: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    """Top-level immutable configuration parsed from a GENEX parameter file."""

    gpu_offload: GpuOffloadConfig
    normalization: NormalizationConfig
    mesh: MeshConfig
    numerical_equilibrium: NumericalEquilibriumConfig
    species: tuple[SpeciesConfig, ...]
    time_loop: TimeLoopConfig
    gyrokinetic_system: GyrokineticSystemConfig
    numerical_scheme: NumericalSchemeConfig
    collisions: CollisionConfig
    initial_condition: InitialConditionConfig
    field_solve: FieldSolveConfig
    metadata: dict[str, Any]
