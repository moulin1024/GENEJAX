"""JSON configuration loading for Vlasov initialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .fieldline import FieldlineMappingConfig
from .types import (
    EquilibriumSourceConfig,
    InitialConditionConfig,
    NormalizationConfig,
    PhiGridConfig,
    ProfileConfig,
    SineProfileConfig,
    SpeciesConfig,
    StaticRhsConfig,
    TimestepConfig,
    VelocityGridConfig,
    VlasovConfig,
)


def _sine_profile_config(raw: dict[str, Any] | None) -> SineProfileConfig:
    if raw is None:
        return SineProfileConfig()
    allowed = SineProfileConfig.__dataclass_fields__
    return SineProfileConfig(**{key: value for key, value in raw.items() if key in allowed})


def _profile_config(raw: dict[str, Any]) -> ProfileConfig:
    allowed = ProfileConfig.__dataclass_fields__
    values = {key: value for key, value in raw.items() if key in allowed and key not in {"density_sine", "temperature_sine"}}
    return ProfileConfig(
        **values,
        density_sine=_sine_profile_config(raw.get("density_sine")),
        temperature_sine=_sine_profile_config(raw.get("temperature_sine")),
    )


def _species_config(raw: dict[str, Any]) -> SpeciesConfig:
    profile = _profile_config(raw.get("profile", {}))
    allowed = SpeciesConfig.__dataclass_fields__
    values = {key: value for key, value in raw.items() if key in allowed and key != "profile"}
    return SpeciesConfig(profile=profile, **values)


def load_config(path: Path) -> VlasovConfig:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("vlasov config must be a JSON object")

    velocity = VelocityGridConfig(**raw.get("velocity", {}))
    phi = PhiGridConfig(**raw.get("phi", {}))
    initial_condition = InitialConditionConfig(**raw.get("initial_condition", {}))
    normalization = NormalizationConfig(**raw.get("normalization", {}))
    timestep = TimestepConfig(**raw.get("timestep", {}))
    static_rhs_raw = raw.get("static_rhs", raw.get("params_numerical_scheme", {}))
    static_rhs_values = {
        key: value
        for key, value in static_rhs_raw.items()
        if key in StaticRhsConfig.__dataclass_fields__
    }
    gyrokinetic_raw = raw.get("gyrokinetic_system", raw.get("params_gyrokinetic_system", {}))
    static_rhs_values.update(
        {
            key: value
            for key, value in gyrokinetic_raw.items()
            if key in StaticRhsConfig.__dataclass_fields__
        }
    )
    static_rhs = StaticRhsConfig(**static_rhs_values)
    if str(static_rhs.advection_scheme).lower() != "centered":
        raise ValueError("only GENEX centered static_rhs.advection_scheme is supported")
    fieldline_raw = raw.get("fieldline_mapping", {})
    fieldline_path = Path(fieldline_raw.get("path", "fieldline_mapping.h5"))
    fieldline_allowed = FieldlineMappingConfig.__dataclass_fields__
    fieldline_values = {key: value for key, value in fieldline_raw.items() if key in fieldline_allowed and key != "path"}
    species = tuple(_species_config(item) for item in raw.get("species", [{}]))
    if not species:
        raise ValueError("at least one species is required")

    base = path.parent
    equilibrium_domain = Path(raw.get("equilibrium_domain", "equilibrium_domain.h5"))
    equilibrium_source_raw = raw.get("equilibrium_source", raw.get("equilibrium", {}))
    source_path = equilibrium_source_raw.get("path") if isinstance(equilibrium_source_raw, dict) else None
    equilibrium_source_path = Path(source_path) if source_path else None
    output_h5 = Path(raw.get("output_h5", "vlasov_initial_state.h5"))
    if not equilibrium_domain.is_absolute():
        equilibrium_domain = base / equilibrium_domain
    if equilibrium_source_path is not None and not equilibrium_source_path.is_absolute():
        equilibrium_source_path = base / equilibrium_source_path
    if not fieldline_path.is_absolute():
        fieldline_path = base / fieldline_path
    if not output_h5.is_absolute():
        output_h5 = base / output_h5
    if "dphi" not in fieldline_values:
        fieldline_values["dphi"] = raw.get("phi", {}).get("phi_max", 2.0 * 3.141592653589793) / max(
            1,
            int(raw.get("phi", {}).get("n_phi", 1)),
        )

    equilibrium_source = EquilibriumSourceConfig(
        path=equilibrium_source_path,
        spacing=(
            float(equilibrium_source_raw["spacing"])
            if isinstance(equilibrium_source_raw, dict) and "spacing" in equilibrium_source_raw
            else None
        ),
        ghost_layers=(
            int(equilibrium_source_raw.get("ghost_layers", 2))
            if isinstance(equilibrium_source_raw, dict)
            else 2
        ),
        require_vessel=(
            bool(equilibrium_source_raw.get("require_vessel", True))
            if isinstance(equilibrium_source_raw, dict)
            else True
        ),
    )

    return VlasovConfig(
        equilibrium_domain=equilibrium_domain,
        equilibrium_source=equilibrium_source,
        fieldline_mapping=FieldlineMappingConfig(path=fieldline_path, **fieldline_values),
        output_h5=output_h5,
        velocity=velocity,
        phi=phi,
        initial_condition=initial_condition,
        normalization=normalization,
        timestep=timestep,
        static_rhs=static_rhs,
        species=species,
    )
