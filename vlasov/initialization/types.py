"""Shared dataclasses for Vlasov initialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .fieldline import FieldlineMapping, FieldlineMappingConfig


@dataclass(frozen=True)
class VelocityGridConfig:
    vp_min: float = -4.0
    vp_max: float = 4.0
    length_vp: float | None = None
    n_vp: int = 16
    mu_min: float = 0.0
    mu_max: float = 4.0
    length_mu: float | None = None
    n_mu: int = 8
    quad_type_vp: str = "simpson"
    grid_type_mu: str = "gauss-laguerre"


@dataclass(frozen=True)
class PhiGridConfig:
    n_phi: int = 1
    phi_max: float = 2.0 * np.pi


@dataclass(frozen=True)
class SineProfileConfig:
    rho_min: float = 0.0
    rho_max: float = 1.0
    amp_min: float = 0.0
    amp_max: float = 1.0


@dataclass(frozen=True)
class ProfileConfig:
    type: str = "uniform"
    density: float = 1.0
    temperature: float = 1.0
    density_type: str | None = None
    temperature_type: str | None = None
    density_sine: SineProfileConfig = field(default_factory=SineProfileConfig)
    temperature_sine: SineProfileConfig = field(default_factory=SineProfileConfig)
    density_amplitude: float = 0.0
    temperature_amplitude: float = 0.0
    r0: float | None = None
    z0: float | None = None
    width: float = 1.0


@dataclass(frozen=True)
class SpeciesConfig:
    name: str = "ion"
    mass: float = 1.0
    charge: float = 1.0
    temp_scaling: float = 1.0
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    dist_initial: str = "maxwellian"


@dataclass(frozen=True)
class InitialConditionConfig:
    initial_perturbation: str = "none"
    noise_level: float = 1.0e-3
    noise_seed: int = 1
    use_canonical_maxw: bool = False


@dataclass(frozen=True)
class NormalizationConfig:
    m_ref: float = 1.0
    t_ref: float = 1.0
    n_ref: float = 1.0
    l_ref: float = 1.0
    b_ref: float = 1.0

    @property
    def rho_ref(self) -> float:
        c_ref = 9.787151386e3 * np.sqrt((self.t_ref * 1.0e3) / self.m_ref)
        return c_ref * self.m_ref / self.b_ref * 1.043968492e-8

    @property
    def beta_ref(self) -> float:
        return 403.0e-5 * self.n_ref * self.t_ref / (self.b_ref * self.b_ref)


@dataclass(frozen=True)
class TimestepConfig:
    dt: float = 1.0e-3
    scheme: str = "rk4"


@dataclass(frozen=True)
class StaticRhsConfig:
    int_order: int = 3
    advection_scheme: str = "centered"
    hyp_y: float = 0.0
    hyp_xz: float = 0.0
    hyp_vp: float = 0.0
    buf_zone_size: int = 2
    buf_zone_strength: float = 1.0
    buf_zone_size_axis: int = 0
    buf_zone_strength_axis: float = 1.0
    with_rhs: bool = True
    with_em_flutter: bool = True
    with_nlin_polarization: bool = True
    with_bpar: bool = False
    flr_model: str = "lwa"


@dataclass(frozen=True)
class EquilibriumSourceConfig:
    path: Path | None = None
    spacing: float | None = None
    ghost_layers: int = 2
    require_vessel: bool = True


@dataclass(frozen=True)
class VlasovConfig:
    equilibrium_domain: Path = Path("equilibrium_domain.h5")
    equilibrium_source: EquilibriumSourceConfig = field(default_factory=EquilibriumSourceConfig)
    fieldline_mapping: FieldlineMappingConfig = field(default_factory=FieldlineMappingConfig)
    output_h5: Path = Path("vlasov_initial_state.h5")
    velocity: VelocityGridConfig = field(default_factory=VelocityGridConfig)
    phi: PhiGridConfig = field(default_factory=PhiGridConfig)
    initial_condition: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    timestep: TimestepConfig = field(default_factory=TimestepConfig)
    static_rhs: StaticRhsConfig = field(default_factory=StaticRhsConfig)
    species: tuple[SpeciesConfig, ...] = field(default_factory=lambda: (SpeciesConfig(),))


@dataclass(frozen=True)
class EquilibriumMesh:
    path: Path
    r: np.ndarray
    z: np.ndarray
    rr: np.ndarray
    zz: np.ndarray
    active_mask: np.ndarray
    ghost_mask: np.ndarray
    boundary_mask: np.ndarray
    included_mask: np.ndarray
    point_i: np.ndarray
    point_j: np.ndarray
    point_r: np.ndarray
    point_z: np.ndarray
    point_rho: np.ndarray
    point_profile_rho: np.ndarray
    point_district: np.ndarray
    point_psi_norm: np.ndarray
    point_absB: np.ndarray
    point_normb_tor_times_r: np.ndarray
    point_curl_normb_y: np.ndarray
    point_not_in_target: np.ndarray | None
    active_points: np.ndarray
    ghost_points: np.ndarray
    boundary_points: np.ndarray
    inner_points: np.ndarray
    spacing_r: float
    spacing_z: float
    metadata: dict[str, Any]
    point_dabsBdx: np.ndarray | None = None
    point_dabsBdy: np.ndarray | None = None
    point_dabsBdz: np.ndarray | None = None
    point_normb_R: np.ndarray | None = None
    point_normb_Z: np.ndarray | None = None
    point_inv_g: np.ndarray | None = None
    point_dgyxdy_over_g: np.ndarray | None = None
    point_dgyzdy_over_g: np.ndarray | None = None
    point_dgyxdz_over_g: np.ndarray | None = None
    point_dgyzdx_over_g: np.ndarray | None = None
    point_immersed_alpha: np.ndarray | None = None
    point_immersed_boundary_distance: np.ndarray | None = None
    neighbor_indices: np.ndarray | None = None
    buf_zone: np.ndarray | None = None

    @property
    def n_points(self) -> int:
        return int(self.point_r.size)


@dataclass(frozen=True)
class VelocityGrid:
    vp: np.ndarray
    vp_weights: np.ndarray
    mu: np.ndarray
    mu_weights: np.ndarray


@dataclass(frozen=True)
class PhiGrid:
    phi: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class Profile:
    density: np.ndarray
    temperature: np.ndarray


@dataclass(frozen=True)
class OperatorBundle:
    boundary_condition: str
    parallel_connection: str
    rhs_static: str
    rhs_dynamic: str
    moments: str
    collisions: str
    sources: str


@dataclass
class StateVector:
    distribution: np.ndarray
    density: np.ndarray
    temperature: np.ndarray
    electrostatic_potential: np.ndarray
    parallel_vector_potential: np.ndarray
    parallel_magnetic_perturbation: np.ndarray
    parallel_electric_field: np.ndarray


@dataclass
class RK4Timestep:
    dt: float
    nodes: np.ndarray
    weights: np.ndarray
    state: StateVector
    initial_state: StateVector
    increment: StateVector
    k: StateVector


@dataclass(frozen=True)
class VlasovInitialization:
    config: VlasovConfig
    mesh: EquilibriumMesh
    fieldline_mapping: FieldlineMapping | None
    velocity_grid: VelocityGrid
    phi_grid: PhiGrid
    profiles: tuple[Profile, ...]
    operators: OperatorBundle
    timestep: RK4Timestep
    canonical_rho: np.ndarray | None = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class DeviceStateVector:
    distribution: Any
    density: Any
    temperature: Any
    electrostatic_potential: Any
    parallel_vector_potential: Any
    parallel_magnetic_perturbation: Any
    parallel_electric_field: Any


@dataclass(frozen=True)
class DeviceVlasovInitialization:
    config: VlasovConfig
    mesh: EquilibriumMesh
    fieldline_mapping: FieldlineMapping | None
    fieldline_mapping_metadata: dict[str, Any]
    mapping_bcoo: Any
    velocity_grid: VelocityGrid
    phi_grid: PhiGrid
    profiles: tuple[Profile, ...]
    operators: OperatorBundle
    state: DeviceStateVector
    canonical_rho: Any = None
    active_points: Any = None
    boundary_points: Any = None
    ghost_points: Any = None
    inner_points: Any = None
    vp: Any = None
    vp_weights: Any = None
    mu: Any = None
    mu_weights: Any = None
    phi: Any = None
    mapping_positive1: Any = None
    mapping_positive2: Any = None
    mapping_negative1: Any = None
    mapping_negative2: Any = None
    fieldline_length_positive1: Any = None
    fieldline_length_positive2: Any = None
    fieldline_length_negative1: Any = None
    fieldline_length_negative2: Any = None
    timings: dict[str, float] = field(default_factory=dict)
