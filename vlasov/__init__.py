"""Vlasov initialization utilities for equilibrium-domain meshes."""

from .initialization import (
    EquilibriumMesh,
    DeviceStateVector,
    DeviceVlasovInitialization,
    FieldlineMapping,
    FieldlineMappingConfig,
    OperatorBundle,
    PhiGrid,
    Profile,
    ProfileConfig,
    RK4Timestep,
    SpeciesConfig,
    StateVector,
    StaticRhsConfig,
    TimestepConfig,
    VelocityGrid,
    VelocityGridConfig,
    VlasovConfig,
    VlasovInitialization,
    load_config,
    load_device_restart_h5,
    load_equilibrium_mesh,
    load_fieldline_mapping,
    device_restart_summary,
    summary,
    validate_fieldline_mapping,
    write_device_restart_h5,
    write_initialization_h5,
)


def __getattr__(name: str):
    if name in {"initialize", "initialize_runtime_jax"}:
        from .initialization import initialize, initialize_runtime_jax

        return {"initialize": initialize, "initialize_runtime_jax": initialize_runtime_jax}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EquilibriumMesh",
    "DeviceStateVector",
    "DeviceVlasovInitialization",
    "FieldlineMapping",
    "FieldlineMappingConfig",
    "OperatorBundle",
    "PhiGrid",
    "Profile",
    "ProfileConfig",
    "RK4Timestep",
    "SpeciesConfig",
    "StateVector",
    "StaticRhsConfig",
    "TimestepConfig",
    "VelocityGrid",
    "VelocityGridConfig",
    "VlasovConfig",
    "VlasovInitialization",
    "initialize",
    "initialize_runtime_jax",
    "load_config",
    "load_device_restart_h5",
    "load_equilibrium_mesh",
    "load_fieldline_mapping",
    "device_restart_summary",
    "summary",
    "validate_fieldline_mapping",
    "write_device_restart_h5",
    "write_initialization_h5",
]
