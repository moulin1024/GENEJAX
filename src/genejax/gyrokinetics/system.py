"""Backend-neutral description of a gyrokinetic simulation system."""

from __future__ import annotations

from typing import Any, NamedTuple


class FieldGeometry(NamedTuple):
    """Common field geometry factors with model-facing names."""

    jacobian: Any
    magnetic_field_strength: Any
    curl_unit_b_y: Any
    compute_mask: Any


class Geometry(NamedTuple):
    """Spatial mesh, field-line maps, metric factors, and field-solve geometry."""

    fields: FieldGeometry
    metrics: dict[str, Any]
    field_solver: dict[str, Any]
    ohms_law: dict[str, Any]


class VelocitySpace(NamedTuple):
    """Parallel velocity and magnetic-moment quadrature data."""

    parallel_velocity: Any
    magnetic_moment: Any
    parallel_velocity_weights: Any
    magnetic_moment_weights: Any
    quadrature: Any


class SpeciesSet(NamedTuple):
    """Species ordering and immutable species parameters."""

    names: tuple[str, ...]
    parameters: Any


class Numerics(NamedTuple):
    """Discretization and timestep choices for the mathematical system."""

    timestep: Any
    with_b_parallel: bool
    collision_model: str
    use_canonical_maxwellian: bool
    equilibrium_type: int


class GyrokineticSystem(NamedTuple):
    """Immutable mathematical system plus an injected backend context."""

    geometry: Geometry
    velocity_space: VelocitySpace
    species: SpeciesSet
    numerics: Numerics
    execution_static: Any
