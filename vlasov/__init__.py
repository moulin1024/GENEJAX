"""Vlasov initialization utilities for equilibrium-domain meshes."""

from .initialization import (
    EquilibriumMesh,
    FieldlineMapping,
    FieldlineMappingConfig,
    OperatorBundle,
    PhiGrid,
    Profile,
    ProfileConfig,
    RK4Timestep,
    SpeciesConfig,
    StateVector,
    TimestepConfig,
    VelocityGrid,
    VelocityGridConfig,
    VlasovConfig,
    VlasovInitialization,
    load_config,
    load_equilibrium_mesh,
    load_fieldline_mapping,
    summary,
    validate_fieldline_mapping,
    write_initialization_h5,
)


def __getattr__(name: str):
    if name == "initialize":
        from .initialization import initialize

        return initialize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EquilibriumMesh",
    "FieldlineMapping",
    "FieldlineMappingConfig",
    "OperatorBundle",
    "PhiGrid",
    "Profile",
    "ProfileConfig",
    "RK4Timestep",
    "SpeciesConfig",
    "StateVector",
    "TimestepConfig",
    "VelocityGrid",
    "VelocityGridConfig",
    "VlasovConfig",
    "VlasovInitialization",
    "initialize",
    "load_config",
    "load_equilibrium_mesh",
    "load_fieldline_mapping",
    "summary",
    "validate_fieldline_mapping",
    "write_initialization_h5",
]
