"""Mathematical description of a gyrokinetic simulation system."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.execution.jax.types import JaxStaticContext
from refactor.numerics.velocity_space import make_velocity_quadrature


class FieldGeometry(NamedTuple):
    """Common field geometry factors with physics-facing names."""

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
    """Immutable mathematical system paired with its JAX execution data.

    The named fields are the reader-facing decomposition; ``execution_static`` is
    the compact executable representation consumed by the JAX kernels.
    """

    geometry: Geometry
    velocity_space: VelocitySpace
    species: SpeciesSet
    numerics: Numerics
    execution_static: JaxStaticContext


def system_from_static(static: JaxStaticContext) -> GyrokineticSystem:
    """Wrap a JAX static context in math-first system names."""

    return GyrokineticSystem(
        geometry=Geometry(
            fields=FieldGeometry(
                jacobian=static.field_input_arrays["jacobian"],
                magnetic_field_strength=static.field_input_arrays["abs_b"],
                curl_unit_b_y=static.field_input_arrays["curl_normb_y"],
                compute_mask=static.field_input_arrays["is_compute"],
            ),
            metrics=static.field_input_arrays | static.static_arrays,
            field_solver=static.field_solver_arrays,
            ohms_law=static.ohms_arrays,
        ),
        velocity_space=VelocitySpace(
            parallel_velocity=static.field_input_arrays["vp"],
            magnetic_moment=static.field_input_arrays["mu"],
            parallel_velocity_weights=static.field_input_arrays["vp_weights"],
            magnetic_moment_weights=static.field_input_arrays["mu_weights"],
            quadrature=make_velocity_quadrature(
                static.field_input_arrays["vp"],
                static.field_input_arrays["mu"],
                static.field_input_arrays["vp_weights"],
                static.field_input_arrays["mu_weights"],
            ),
        ),
        species=SpeciesSet(
            names=static.species_names,
            parameters=static.static_species_params,
        ),
        numerics=Numerics(
            timestep=static.config.dt,
            with_b_parallel=bool(static.config.with_bpar),
            collision_model=str(static.config.coll_type),
            use_canonical_maxwellian=bool(static.config.use_canonical_maxw),
            equilibrium_type=int(static.config.equilibrium_type),
        ),
        execution_static=static,
    )


def execution_static(system: GyrokineticSystem | JaxStaticContext) -> JaxStaticContext:
    """Return the executable JAX static context for a system-like object."""

    if isinstance(system, GyrokineticSystem):
        return system.execution_static
    return system
