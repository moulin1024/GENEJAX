"""Initialization package for the Python Vlasov path."""

from .config import load_config
from .mesh import load_equilibrium_mesh
from .output import (
    device_restart_summary,
    load_device_restart_h5,
    summary,
    write_device_restart_h5,
    write_initialization_h5,
)
from .types import (
    DeviceStateVector,
    DeviceVlasovInitialization,
    EquilibriumMesh,
    OperatorBundle,
    PhiGrid,
    PhiGridConfig,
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
)
from .fieldline import (
    FieldlineMapping,
    FieldlineMappingConfig,
    load_fieldline_mapping,
    validate_fieldline_mapping,
)


def __getattr__(name: str):
    if name in {"initialize", "initialize_runtime_jax", "main"}:
        from .core import initialize, initialize_runtime_jax, main

        return {"initialize": initialize, "initialize_runtime_jax": initialize_runtime_jax, "main": main}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EquilibriumMesh",
    "DeviceStateVector",
    "DeviceVlasovInitialization",
    "FieldlineMapping",
    "FieldlineMappingConfig",
    "OperatorBundle",
    "PhiGrid",
    "PhiGridConfig",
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
    "load_equilibrium_mesh",
    "load_fieldline_mapping",
    "main",
    "device_restart_summary",
    "load_device_restart_h5",
    "summary",
    "validate_fieldline_mapping",
    "write_device_restart_h5",
    "write_initialization_h5",
]
